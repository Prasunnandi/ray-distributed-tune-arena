"""Ray-pattern distributed ASHA scheduler, GPU placement groups, and orchestrator."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Generic, Sequence, TypeVar

import numpy as np

from src.lora_engine import (
    LoRAConfig,
    PyTorchLoRATrainable,
    VRAMBreakdown,
    estimate_lora_memory_and_comm,
)
from src.search_space import (
    BaseSampler,
    ParetoFrontier,
    ParetoPoint,
    RandomSampler,
    SearchSpace,
    TPESampler,
    TrialObservation,
    default_lora_search_space,
)

T = TypeVar("T")


class TrialStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    TERMINATED = "TERMINATED"
    COMPLETED = "COMPLETED"
    ERROR = "ERROR"


@dataclass(frozen=True)
class GPUNodeSpec:
    """Physical or virtual multi-GPU node specification."""

    node_id: str
    gpu_type: str
    num_gpus: int
    vram_per_gpu_gb: float
    interconnect: str = "NVLink"
    link_bandwidth_gbps: float = 600.0
    link_latency_us: float = 2.5


@dataclass
class PlacementGroup:
    """Atomic GPU reservation bundle modeled after Ray PlacementGroup."""

    pg_id: str
    node_id: str
    gpu_type: str
    gpu_indices: tuple[int, ...]
    vram_per_gpu_gb: float
    interconnect: str
    link_bandwidth_gbps: float
    link_latency_us: float

    @property
    def world_size(self) -> int:
        return len(self.gpu_indices)


class ClusterResourceManager:
    """Thread-safe GPU cluster topology manager with gang-scheduled PlacementGroups."""

    def __init__(self, nodes: Sequence[GPUNodeSpec] | None = None) -> None:
        if nodes is None:
            nodes = [
                GPUNodeSpec(
                    node_id="node-a100-0",
                    gpu_type="A100-80GB",
                    num_gpus=4,
                    vram_per_gpu_gb=80.0,
                    interconnect="NVLink",
                    link_bandwidth_gbps=600.0,
                    link_latency_us=2.0,
                ),
                GPUNodeSpec(
                    node_id="node-l4-1",
                    gpu_type="L4-24GB",
                    num_gpus=4,
                    vram_per_gpu_gb=24.0,
                    interconnect="PCIe-Gen4",
                    link_bandwidth_gbps=64.0,
                    link_latency_us=12.0,
                ),
            ]
        self.nodes: dict[str, GPUNodeSpec] = {n.node_id: n for n in nodes}
        self._free_gpus: dict[str, list[int]] = {
            n.node_id: list(range(n.num_gpus)) for n in nodes
        }
        self._active_pgs: dict[str, PlacementGroup] = {}
        self._lock = threading.Lock()

    @property
    def total_gpus(self) -> int:
        return sum(n.num_gpus for n in self.nodes.values())

    def available_gpus(self) -> int:
        with self._lock:
            return sum(len(v) for v in self._free_gpus.values())

    def allocate(
        self,
        world_size: int,
        required_vram_gb: float,
    ) -> PlacementGroup | None:
        """Allocate `world_size` GPUs on the best fitting node (NVLink preferred)."""
        with self._lock:
            # Prefer nodes with enough free GPUs and sufficient VRAM, sorted by highest bandwidth
            candidates = sorted(
                self.nodes.values(),
                key=lambda n: (-n.link_bandwidth_gbps, n.vram_per_gpu_gb),
            )
            for node in candidates:
                if node.vram_per_gpu_gb < required_vram_gb:
                    continue
                free = self._free_gpus[node.node_id]
                if len(free) >= world_size:
                    leased = tuple(free[:world_size])
                    self._free_gpus[node.node_id] = free[world_size:]
                    pg = PlacementGroup(
                        pg_id=f"pg-{uuid.uuid4().hex[:8]}",
                        node_id=node.node_id,
                        gpu_type=node.gpu_type,
                        gpu_indices=leased,
                        vram_per_gpu_gb=node.vram_per_gpu_gb,
                        interconnect=node.interconnect,
                        link_bandwidth_gbps=node.link_bandwidth_gbps,
                        link_latency_us=node.link_latency_us,
                    )
                    self._active_pgs[pg.pg_id] = pg
                    return pg
            return None

    def release(self, pg_id: str) -> None:
        with self._lock:
            pg = self._active_pgs.pop(pg_id, None)
            if pg is not None:
                self._free_gpus[pg.node_id].extend(pg.gpu_indices)
                self._free_gpus[pg.node_id].sort()

    def can_ever_fit(self, world_size: int, required_vram_gb: float) -> bool:
        return any(
            n.num_gpus >= world_size and n.vram_per_gpu_gb >= required_vram_gb
            for n in self.nodes.values()
        )

    def topology_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_gpus": self.total_gpus,
                "available_gpus": sum(len(v) for v in self._free_gpus.values()),
                "active_placement_groups": len(self._active_pgs),
                "nodes": [
                    {
                        "node_id": n.node_id,
                        "gpu_type": n.gpu_type,
                        "num_gpus": n.num_gpus,
                        "free_gpus": len(self._free_gpus[n.node_id]),
                        "vram_per_gpu_gb": n.vram_per_gpu_gb,
                        "interconnect": n.interconnect,
                        "link_bandwidth_gbps": n.link_bandwidth_gbps,
                        "link_latency_us": n.link_latency_us,
                    }
                    for n in self.nodes.values()
                ],
            }


@dataclass
class ObjectRef(Generic[T]):
    """Ray-pattern ObjectRef wrapping an asynchronous actor future."""

    object_id: str
    future: concurrent.futures.Future[T]
    trial_id: str = ""


def ray_get(ref: ObjectRef[T]) -> T:
    return ref.future.result()


def ray_wait(
    refs: Sequence[ObjectRef[T]],
    num_returns: int = 1,
    timeout: float | None = None,
) -> tuple[list[ObjectRef[T]], list[ObjectRef[T]]]:
    """Wait until at least `num_returns` ObjectRefs complete, returning (ready, pending)."""
    if not refs:
        return [], []
    fut_to_ref = {r.future: r for r in refs}
    ready: list[ObjectRef[T]] = []
    pending_futs = set(fut_to_ref.keys())

    while pending_futs and len(ready) < num_returns:
        done, not_done = concurrent.futures.wait(
            pending_futs,
            timeout=timeout,
            return_when=concurrent.futures.FIRST_COMPLETED,
        )
        if not done:
            break
        for f in done:
            ready.append(fut_to_ref[f])
        pending_futs = not_done
        if timeout is not None:
            break

    pending = [fut_to_ref[f] for f in pending_futs]
    return ready, pending


@dataclass
class Trial:
    """Stateful hyperparameter trial managed by ASHA and PlacementGroups."""

    trial_id: str
    config: dict[str, Any]
    lora_config: LoRAConfig
    status: TrialStatus = TrialStatus.PENDING
    current_step: int = 0
    last_metric: float = float("inf")
    best_metric: float = float("inf")
    peak_vram_gb: float = 0.0
    total_wall_ms: float = 0.0
    comm_overhead_ms: float = 0.0
    metric_history: list[dict[str, Any]] = field(default_factory=list)
    checkpoint_id: str | None = None
    placement_group_id: str | None = None
    error_reason: str | None = None
    bracket_id: int = 0

    def record_result(self, result: dict[str, Any], metric_name: str, mode: str) -> None:
        self.current_step = int(result["training_iteration"])
        val = float(result[metric_name])
        self.last_metric = val
        if mode == "min":
            self.best_metric = min(self.best_metric, val)
        else:
            if self.best_metric == float("inf"):
                self.best_metric = val
            else:
                self.best_metric = max(self.best_metric, val)
        self.peak_vram_gb = max(self.peak_vram_gb, float(result.get("peak_vram_gb", 0.0)))
        self.total_wall_ms += float(result.get("step_wall_ms", 0.0))
        self.comm_overhead_ms += float(result.get("comm_overhead_ms", 0.0))
        self.metric_history.append(dict(result))


class CheckpointStore:
    """Top-K bounded checkpoint store for ASHA pause/resume and fault tolerance."""

    def __init__(self, max_checkpoints: int = 32) -> None:
        self.max_checkpoints = max_checkpoints
        self._store: dict[str, tuple[float, dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def put(self, trial_id: str, metric: float, payload: dict[str, Any]) -> str:
        ckpt_id = f"ckpt-{trial_id}-step-{payload.get('current_step', 0)}"
        with self._lock:
            self._store[ckpt_id] = (metric, copy.deepcopy(payload))
            if len(self._store) > self.max_checkpoints:
                # Evict worst-metric checkpoint
                worst_id = max(self._store.items(), key=lambda kv: kv[1][0])[0]
                self._store.pop(worst_id, None)
        return ckpt_id

    def get(self, ckpt_id: str) -> dict[str, Any] | None:
        with self._lock:
            item = self._store.get(ckpt_id)
            return copy.deepcopy(item[1]) if item is not None else None

    def delete(self, ckpt_id: str | None) -> None:
        if ckpt_id is None:
            return
        with self._lock:
            self._store.pop(ckpt_id, None)

    def count(self) -> int:
        with self._lock:
            return len(self._store)


@dataclass
class RungState:
    """Recorded evaluations and promoted trial IDs at a single ASHA rung milestone."""

    milestone: int
    recorded: dict[str, float] = field(default_factory=dict)
    promoted: set[str] = field(default_factory=set)
    paused: set[str] = field(default_factory=set)


class TrialScheduler:
    """Base scheduler interface modeled after Ray Tune TrialScheduler."""

    def on_trial_add(self, trial: Trial) -> None:
        pass

    def on_trial_result(self, trial: Trial, result: dict[str, Any]) -> str:
        raise NotImplementedError

    def choose_trial_to_resume(self, paused_trials: Sequence[Trial]) -> Trial | None:
        return None

    def flush_paused(self, paused_trials: Sequence[Trial]) -> tuple[Trial | None, list[Trial]]:
        return None, []

    def summary(self) -> dict[str, Any]:
        return {}


class FIFOScheduler(TrialScheduler):
    """Baseline FIFO scheduler running every trial to `max_t` without early stopping."""

    def __init__(self, max_t: int = 27) -> None:
        self.max_t = max_t

    def on_trial_result(self, trial: Trial, result: dict[str, Any]) -> str:
        step = int(result["training_iteration"])
        return "STOP" if step >= self.max_t else "CONTINUE"


class MedianStoppingScheduler(TrialScheduler):
    """Stops a trial if its metric at step t is worse than the running median at step t."""

    def __init__(
        self,
        metric: str = "val_loss",
        mode: str = "min",
        max_t: int = 27,
        grace_period: int = 3,
        min_samples_required: int = 3,
    ) -> None:
        self.metric = metric
        self.mode = mode
        self.max_t = max_t
        self.grace_period = grace_period
        self.min_samples_required = min_samples_required
        self._step_history: dict[int, list[float]] = {}

    def on_trial_result(self, trial: Trial, result: dict[str, Any]) -> str:
        step = int(result["training_iteration"])
        val = float(result[self.metric])
        hist = self._step_history.setdefault(step, [])
        hist.append(val)

        if step >= self.max_t:
            return "STOP"
        if step < self.grace_period or len(hist) < self.min_samples_required:
            return "CONTINUE"

        median_val = float(np.median(hist))
        if self.mode == "min" and val > median_val:
            return "STOP"
        if self.mode == "max" and val < median_val:
            return "STOP"
        return "CONTINUE"


class ASHAScheduler(TrialScheduler):
    """Asynchronous Successive Halving Algorithm (ASHA) with non-blocking rung promotion."""

    CONTINUE = "CONTINUE"
    PAUSE = "PAUSE"
    STOP = "STOP"

    def __init__(
        self,
        metric: str = "val_loss",
        mode: str = "min",
        max_t: int = 27,
        grace_period: int = 1,
        reduction_factor: int = 3,
        brackets: int = 1,
    ) -> None:
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode}")
        if reduction_factor < 2:
            raise ValueError("reduction_factor must be >= 2")
        if grace_period < 1 or max_t < grace_period:
            raise ValueError("Require 1 <= grace_period <= max_t")
        if brackets < 1:
            raise ValueError("brackets must be >= 1")

        self.metric = metric
        self.mode = mode
        self.max_t = max_t
        self.grace_period = grace_period
        self.reduction_factor = reduction_factor
        self.num_brackets = brackets
        self._bracket_counter = 0

        self.brackets: list[list[RungState]] = []
        for s in range(brackets):
            rungs: list[RungState] = []
            k = 0
            while True:
                milestone = int(grace_period * (reduction_factor ** (k + s)))
                if milestone > max_t:
                    break
                rungs.append(RungState(milestone=milestone))
                k += 1
            if not rungs:
                rungs.append(RungState(milestone=grace_period))
            self.brackets.append(rungs)

    def on_trial_add(self, trial: Trial) -> None:
        trial.bracket_id = self._bracket_counter % self.num_brackets
        self._bracket_counter += 1

    def _is_better_than_or_equal(self, val: float, cutoff: float) -> bool:
        return val <= cutoff if self.mode == "min" else val >= cutoff

    def _sorted_recorded(self, rung: RungState) -> list[tuple[str, float]]:
        return sorted(
            rung.recorded.items(),
            key=lambda kv: (kv[1] if self.mode == "min" else -kv[1], kv[0]),
        )

    def _cutoff(self, rung: RungState) -> float:
        vals = list(rung.recorded.values())
        pct = (100.0 / self.reduction_factor) if self.mode == "min" else (100.0 * (1.0 - 1.0 / self.reduction_factor))
        return float(np.percentile(vals, pct))

    def on_trial_result(self, trial: Trial, result: dict[str, Any]) -> str:
        step = int(result["training_iteration"])
        val = float(result[self.metric])

        if not math.isfinite(val):
            return self.STOP

        rungs = self.brackets[trial.bracket_id]
        # Highest milestone reaches max_t or stops at max_t
        if step >= self.max_t:
            top_rung = rungs[-1]
            if top_rung.milestone == step:
                top_rung.recorded[trial.trial_id] = val
            return self.STOP

        # Check highest matching rung milestone for this step
        matching = [r for r in rungs if r.milestone == step]
        if not matching:
            return self.CONTINUE

        rung = matching[0]
        if step == rungs[-1].milestone and step >= self.max_t:
            rung.recorded[trial.trial_id] = val
            return self.STOP

        rung.recorded[trial.trial_id] = val
        n = len(rung.recorded)

        # Before `eta` completions exist at this rung, pause rather than prematurely promote or kill.
        if n < self.reduction_factor:
            rung.paused.add(trial.trial_id)
            return self.PAUSE

        cutoff = self._cutoff(rung)
        if self._is_better_than_or_equal(val, cutoff):
            rung.promoted.add(trial.trial_id)
            rung.paused.discard(trial.trial_id)
            return self.CONTINUE

        return self.STOP

    def choose_trial_to_resume(self, paused_trials: Sequence[Trial]) -> Trial | None:
        """Resume warmup-paused trials that satisfy the current rung's top-1/eta cutoff."""
        if not paused_trials:
            return None
        paused_by_id = {t.trial_id: t for t in paused_trials}

        # Scan highest rungs first so promising deep trials finish before starting shallow ones.
        best_candidate: tuple[int, float, Trial] | None = None
        for b_rungs in self.brackets:
            for rung in reversed(b_rungs):
                n = len(rung.recorded)
                if n < self.reduction_factor:
                    continue
                cutoff = self._cutoff(rung)
                for tid, val in self._sorted_recorded(rung):
                    if tid in rung.paused and tid in paused_by_id and self._is_better_than_or_equal(val, cutoff):
                        trial = paused_by_id[tid]
                        score = val if self.mode == "min" else -val
                        if (
                            best_candidate is None
                            or rung.milestone > best_candidate[0]
                            or (rung.milestone == best_candidate[0] and score < best_candidate[1])
                        ):
                            best_candidate = (rung.milestone, score, trial)
                        break

        if best_candidate is not None:
            _, _, trial = best_candidate
            for rung in self.brackets[trial.bracket_id]:
                if trial.trial_id in rung.paused and rung.milestone == trial.current_step:
                    rung.paused.discard(trial.trial_id)
                    rung.promoted.add(trial.trial_id)
            return trial
        return None

    def flush_paused(self, paused_trials: Sequence[Trial]) -> tuple[Trial | None, list[Trial]]:
        """When no pending/running trials remain, resolve remaining paused warmup or cutoff-failed trials."""
        if not paused_trials:
            return None, []
        paused_by_id = {t.trial_id: t for t in paused_trials}
        highest_step = max(t.current_step for t in paused_trials)
        tier = [t for t in paused_trials if t.current_step == highest_step]
        tier.sort(
            key=lambda t: (
                t.last_metric if self.mode == "min" else -t.last_metric,
                t.trial_id,
            )
        )
        probe = tier[0]
        matching_rung = next(
            (r for r in self.brackets[probe.bracket_id] if r.milestone == probe.current_step),
            None,
        )
        if matching_rung is not None and len(matching_rung.recorded) >= self.reduction_factor:
            # If rung already promoted at least one trial and reached eta completions, drop non-qualifying paused trials.
            cutoff = self._cutoff(matching_rung)
            if matching_rung.promoted and not self._is_better_than_or_equal(probe.last_metric, cutoff):
                for t in tier:
                    matching_rung.paused.discard(t.trial_id)
                return None, [paused_by_id[t.trial_id] for t in tier]

        if matching_rung is not None:
            matching_rung.paused.discard(probe.trial_id)
            matching_rung.promoted.add(probe.trial_id)

        losers = [paused_by_id[t.trial_id] for t in tier[1:]]
        for loser in losers:
            for rung in self.brackets[loser.bracket_id]:
                rung.paused.discard(loser.trial_id)
        return probe, losers

    def summary(self) -> dict[str, Any]:
        return {
            "brackets": [
                [
                    {
                        "milestone": r.milestone,
                        "recorded": len(r.recorded),
                        "promoted": len(r.promoted),
                        "paused": len(r.paused),
                    }
                    for r in b_rungs
                ]
                for b_rungs in self.brackets
            ]
        }


class TraceReplayTrainable:
    """Deterministic LoRA trace replay & smooth k-NN surrogate over benchmark fixtures."""

    def __init__(
        self,
        config: LoRAConfig,
        traces: Sequence[dict[str, Any]],
        link_bandwidth_gbps: float = 400.0,
        link_latency_us: float = 5.0,
    ) -> None:
        self.config = config
        self.traces = traces
        self.current_step = 0
        self.vram = estimate_lora_memory_and_comm(
            config=config,
            link_bandwidth_gbps=link_bandwidth_gbps,
            link_latency_us=link_latency_us,
        )
        self._exact = self._find_exact_trace()
        self._rung_curve = self._build_loss_curve()

    def _find_exact_trace(self) -> dict[str, Any] | None:
        for tr in self.traces:
            if (
                int(tr["rank"]) == self.config.rank
                and abs(float(tr["alpha"]) - self.config.alpha) < 1e-6
                and abs(float(tr["lr"]) - self.config.lr) < 1e-9
                and tr["target_modules"] == self.config.target_modules
                and bool(tr["use_rslora"]) == bool(self.config.use_rslora)
                and abs(float(tr["dropout"]) - self.config.dropout) < 1e-6
                and int(tr["micro_batch_size"]) == self.config.micro_batch_size
            ):
                return tr
        return None

    @staticmethod
    def _feature_vec(cfg: dict[str, Any] | LoRAConfig) -> np.ndarray:
        if isinstance(cfg, LoRAConfig):
            rank = cfg.rank
            alpha_ratio = cfg.alpha / max(1.0, float(cfg.rank))
            lr = cfg.lr
            dropout = cfg.dropout
            tmod = cfg.target_modules
            rslora = float(cfg.use_rslora)
            bsz = cfg.micro_batch_size
        else:
            rank = int(cfg["rank"])
            alpha_ratio = float(cfg["alpha"]) / max(1.0, float(rank))
            lr = float(cfg["lr"])
            dropout = float(cfg["dropout"])
            tmod = str(cfg["target_modules"])
            rslora = float(bool(cfg["use_rslora"]))
            bsz = int(cfg["micro_batch_size"])

        tmod_map = {"q_v": 0.0, "q_k_v_o": 0.5, "q_k_v_o_mlp": 1.0}
        return np.array(
            [
                (math.log2(rank) - 2.0) / 4.0,
                alpha_ratio - 1.0,
                (math.log10(max(1e-6, lr)) + 5.0) / 2.0,
                dropout * 10.0,
                tmod_map.get(tmod, 0.5),
                rslora,
                (math.log2(max(1, bsz)) - 2.0) / 2.0,
            ],
            dtype=np.float64,
        )

    def _build_loss_curve(self) -> dict[int, float]:
        if self._exact is not None:
            return {int(k): float(v) for k, v in self._exact["rung_val_loss"].items()}

        q = self._feature_vec(self.config)
        dists: list[tuple[float, dict[str, Any]]] = []
        for tr in self.traces:
            v = self._feature_vec(tr)
            d = float(np.linalg.norm(q - v))
            dists.append((d, tr))
        dists.sort(key=lambda x: x[0])
        top_k = dists[:5]
        weights = np.array([1.0 / (d + 0.05) ** 2 for d, _ in top_k], dtype=np.float64)
        weights /= float(np.sum(weights))

        milestones = (1, 3, 9, 27)
        curve: dict[int, float] = {}
        for m in milestones:
            val = sum(float(w) * float(tr["rung_val_loss"][str(m)]) for w, (_, tr) in zip(weights, top_k))
            curve[m] = val
        return curve

    def _interp_loss(self, step: int) -> float:
        keys = sorted(self._rung_curve.keys())
        if step <= keys[0]:
            return self._rung_curve[keys[0]]
        if step >= keys[-1]:
            return self._rung_curve[keys[-1]]
        for idx in range(len(keys) - 1):
            k0, k1 = keys[idx], keys[idx + 1]
            if k0 <= step <= k1:
                t = (math.log(step) - math.log(k0)) / (math.log(k1) - math.log(k0))
                return (1.0 - t) * self._rung_curve[k0] + t * self._rung_curve[k1]
        return self._rung_curve[keys[-1]]

    def step(self) -> dict[str, Any]:
        self.current_step += 1
        val_loss = self._interp_loss(self.current_step)
        base_step_ms = 12.0 + 0.35 * self.config.rank * (1.5 if "mlp" in self.config.target_modules else 1.0)
        wall_ms = (base_step_ms / max(1.0, float(self.config.world_size) * 0.88)) + self.vram.ring_allreduce_ms
        return {
            "training_iteration": self.current_step,
            "train_loss": round(val_loss * 0.94, 6),
            "val_loss": round(val_loss, 6),
            "perplexity": round(math.exp(min(20.0, val_loss)), 4),
            "lr": self.config.lr,
            "grad_norm": round(0.42 / (1.0 + 0.1 * self.current_step), 6),
            "trainable_ratio": round(self.vram.trainable_ratio, 6),
            "peak_vram_gb": self.vram.total_vram_gb,
            "comm_overhead_ms": self.vram.ring_allreduce_ms,
            "step_wall_ms": round(wall_ms, 3),
        }

    def save_checkpoint(self) -> dict[str, Any]:
        return {"current_step": self.current_step, "config": self.config.to_dict()}

    def load_checkpoint(self, ckpt: dict[str, Any]) -> None:
        self.current_step = int(ckpt["current_step"])


@dataclass
class ArenaResult:
    """Summary output of a distributed hyperparameter tuning run."""

    scheduler_name: str
    sampler_name: str
    backend: str
    best_trial: Trial
    trials: list[Trial]
    pareto_frontier: list[ParetoPoint]
    total_gpu_steps: int
    total_wall_time_ms: float
    oom_rejected_count: int
    scheduler_summary: dict[str, Any]
    fifo_baseline_steps: int
    compute_speedup_vs_fifo: float


class DistributedTuneArena:
    """Ray-pattern multi-GPU ASHA + TPE orchestrator executing PyTorch LoRA or trace replay."""

    DEFAULT_TRACE_PATH = Path(__file__).resolve().parent.parent / "data" / "lora_benchmark_traces.json"

    def __init__(
        self,
        search_space: SearchSpace | None = None,
        cluster: ClusterResourceManager | None = None,
        scheduler: TrialScheduler | None = None,
        sampler: BaseSampler | None = None,
        backend: str = "pytorch",
        model_profile: str = "llama3-8b",
        trace_path: str | Path | None = None,
        max_workers: int = 4,
        seed: int = 42,
    ) -> None:
        if backend not in ("pytorch", "replay"):
            raise ValueError(f"Unknown backend: {backend}")
        self.search_space = search_space or default_lora_search_space()
        self.cluster = cluster or ClusterResourceManager()
        self.scheduler = scheduler or ASHAScheduler()
        self.sampler = sampler or TPESampler(self.search_space, mode="min")
        self.backend = backend
        self.model_profile = model_profile
        self.max_workers = max_workers
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.checkpoints = CheckpointStore(max_checkpoints=64)

        self.traces: list[dict[str, Any]] = []
        if backend == "replay" or trace_path is not None:
            path = Path(trace_path) if trace_path is not None else self.DEFAULT_TRACE_PATH
            if path.exists():
                payload = json.loads(path.read_text(encoding="utf-8"))
                self.traces = payload.get("traces", payload) if isinstance(payload, dict) else payload

    def _to_lora_config(self, raw: dict[str, Any]) -> LoRAConfig:
        rank = int(raw["rank"])
        alpha_ratio = float(raw.get("alpha_ratio", 2.0))
        alpha = float(raw.get("alpha", rank * alpha_ratio))
        return LoRAConfig(
            rank=rank,
            alpha=alpha,
            dropout=float(raw.get("dropout", 0.05)),
            target_modules=str(raw.get("target_modules", "q_k_v_o")),
            use_rslora=bool(raw.get("use_rslora", False)),
            lr=float(raw.get("lr", 2e-4)),
            weight_decay=float(raw.get("weight_decay", 0.01)),
            micro_batch_size=int(raw.get("micro_batch_size", 8)),
            world_size=int(raw.get("world_size", 1)),
            model_profile=str(raw.get("model_profile", self.model_profile)),
        )

    def _create_trainable(
        self,
        trial: Trial,
        pg: PlacementGroup,
        max_t: int,
    ) -> PyTorchLoRATrainable | TraceReplayTrainable:
        if self.backend == "pytorch":
            return PyTorchLoRATrainable(
                config=trial.lora_config,
                seed=self.seed + int(trial.trial_id.split("-")[-1]),
                total_steps=max_t,
                batches_per_step=2,
                link_bandwidth_gbps=pg.link_bandwidth_gbps,
            )
        return TraceReplayTrainable(
            config=trial.lora_config,
            traces=self.traces,
            link_bandwidth_gbps=pg.link_bandwidth_gbps,
            link_latency_us=pg.link_latency_us,
        )

    def _run_until_decision(
        self,
        trial: Trial,
        trainable: Any,
        pg: PlacementGroup,
        decision_lock: threading.Lock,
    ) -> tuple[Trial, Any, PlacementGroup, str]:
        """Execute steps on an actor worker until ASHA returns PAUSE or STOP."""
        while True:
            result = trainable.step()
            with decision_lock:
                trial.record_result(result, metric_name="val_loss", mode="min")
                action = self.scheduler.on_trial_result(trial, result)
                self.sampler.observe(
                    TrialObservation(
                        config=trial.config,
                        metric=trial.best_metric,
                        step=trial.current_step,
                        feasible=True,
                        vram_gb=trial.peak_vram_gb,
                    )
                )
            if action != "CONTINUE":
                return trial, trainable, pg, action

    def run(
        self,
        num_samples: int = 24,
        max_t: int = 27,
        fixed_configs: Sequence[dict[str, Any]] | None = None,
    ) -> ArenaResult:
        """Execute distributed Ray-pattern trial scheduling across GPU PlacementGroups."""
        t_start = time.perf_counter()
        decision_lock = threading.Lock()
        all_trials: list[Trial] = []
        pending_queue: list[Trial] = []
        paused_pool: list[Trial] = []
        trainables: dict[str, Any] = {}
        oom_rejected = 0

        if fixed_configs is not None:
            configs_to_run = list(fixed_configs)
        else:
            configs_to_run = []

        total_target = len(configs_to_run) if fixed_configs is not None else num_samples
        created_count = 0

        def make_next_trial(idx: int) -> Trial:
            if fixed_configs is not None:
                raw = dict(configs_to_run[idx])
            else:
                raw = self.sampler.suggest(self.rng)
            lcfg = self._to_lora_config(raw)
            trial = Trial(
                trial_id=f"trial-{idx:04d}",
                config=raw,
                lora_config=lcfg,
            )
            self.scheduler.on_trial_add(trial)
            return trial

        # Pre-seed initial batch up to cluster capacity
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            active_refs: list[ObjectRef[tuple[Trial, Any, PlacementGroup, str]]] = []

            def dispatch_trial(trial: Trial) -> bool:
                nonlocal oom_rejected
                vram: VRAMBreakdown = estimate_lora_memory_and_comm(trial.lora_config)
                req_vram = vram.total_vram_gb + 0.5
                if not self.cluster.can_ever_fit(trial.lora_config.world_size, req_vram):
                    trial.status = TrialStatus.ERROR
                    trial.peak_vram_gb = vram.total_vram_gb
                    trial.error_reason = (
                        f"OOM_PRECHECK: requires {req_vram:.2f}GB across "
                        f"{trial.lora_config.world_size} GPUs"
                    )
                    oom_rejected += 1
                    self.sampler.observe(
                        TrialObservation(
                            config=trial.config,
                            metric=100.0 + vram.total_vram_gb,
                            step=0,
                            feasible=False,
                            vram_gb=vram.total_vram_gb,
                        )
                    )
                    return False

                pg = self.cluster.allocate(trial.lora_config.world_size, req_vram)
                if pg is None:
                    return False

                trial.placement_group_id = pg.pg_id
                trial.status = TrialStatus.RUNNING
                if trial.trial_id not in trainables:
                    trainables[trial.trial_id] = self._create_trainable(trial, pg, max_t)
                    if trial.checkpoint_id is not None:
                        ckpt = self.checkpoints.get(trial.checkpoint_id)
                        if ckpt is not None:
                            trainables[trial.trial_id].load_checkpoint(ckpt)
                fut = executor.submit(
                    self._run_until_decision,
                    trial,
                    trainables[trial.trial_id],
                    pg,
                    decision_lock,
                )
                active_refs.append(
                    ObjectRef(object_id=f"obj-{trial.trial_id}", future=fut, trial_id=trial.trial_id)
                )
                return True

            while created_count < total_target or pending_queue or paused_pool or active_refs:
                # 1. Try resuming promoted paused trials first (higher rungs prioritized)
                while True:
                    resumable = self.scheduler.choose_trial_to_resume(paused_pool)
                    if resumable is None:
                        break
                    if dispatch_trial(resumable):
                        paused_pool.remove(resumable)
                    else:
                        # Put back paused status if cluster is currently saturated
                        for r in getattr(self.scheduler, "brackets", [[]])[resumable.bracket_id]:
                            if r.milestone == resumable.current_step:
                                r.promoted.discard(resumable.trial_id)
                                r.paused.add(resumable.trial_id)
                        break

                # 2. Dispatch pending retries
                still_pending: list[Trial] = []
                for p_trial in pending_queue:
                    if not dispatch_trial(p_trial):
                        still_pending.append(p_trial)
                pending_queue = still_pending

                # 3. Sample and dispatch new trials while resources are free
                while created_count < total_target and self.cluster.available_gpus() > 0:
                    nxt = make_next_trial(created_count)
                    created_count += 1
                    all_trials.append(nxt)
                    dispatched = dispatch_trial(nxt)
                    if not dispatched and nxt.status == TrialStatus.PENDING:
                        pending_queue.append(nxt)
                        break

                # 4. If no active work and no pending new trials, flush paused ASHA candidates
                if not active_refs and not pending_queue and created_count >= total_target and paused_pool:
                    winner, losers = self.scheduler.flush_paused(paused_pool)
                    for loser in losers:
                        paused_pool.remove(loser)
                        loser.status = TrialStatus.TERMINATED
                        self.checkpoints.delete(loser.checkpoint_id)
                    if winner is not None:
                        if dispatch_trial(winner):
                            paused_pool.remove(winner)
                        else:
                            paused_pool.remove(winner)
                            winner.status = TrialStatus.ERROR
                            winner.error_reason = "FLUSH_UNSCHEDULABLE"
                    continue

                if not active_refs:
                    if created_count >= total_target and not pending_queue and not paused_pool:
                        break
                    # Edge case: pending trials exist but none could dispatch right now
                    if pending_queue:
                        for p in pending_queue:
                            if not dispatch_trial(p):
                                p.status = TrialStatus.ERROR
                                p.error_reason = "UNSCHEDULABLE_CLUSTER"
                        pending_queue.clear()
                    continue

                ready_refs, active_refs = ray_wait(active_refs, num_returns=1)
                for ref in ready_refs:
                    trial, trainable, pg, action = ray_get(ref)
                    self.cluster.release(pg.pg_id)
                    trial.placement_group_id = None

                    if action == "PAUSE":
                        trial.status = TrialStatus.PAUSED
                        ckpt_payload = trainable.save_checkpoint()
                        trial.checkpoint_id = self.checkpoints.put(
                            trial.trial_id,
                            trial.best_metric,
                            ckpt_payload,
                        )
                        paused_pool.append(trial)
                    else:
                        if trial.current_step >= max_t:
                            trial.status = TrialStatus.COMPLETED
                        else:
                            trial.status = TrialStatus.TERMINATED
                            self.checkpoints.delete(trial.checkpoint_id)

        wall_ms = (time.perf_counter() - t_start) * 1000.0
        valid_trials = [t for t in all_trials if t.status != TrialStatus.ERROR and math.isfinite(t.best_metric)]
        if not valid_trials:
            best_trial = all_trials[0]
        else:
            best_trial = min(valid_trials, key=lambda t: t.best_metric)

        pareto_inputs = [
            ParetoPoint(
                trial_id=t.trial_id,
                val_loss=t.best_metric,
                peak_vram_gb=t.peak_vram_gb,
                step_wall_ms=t.total_wall_ms / max(1, t.current_step),
                config=t.config,
            )
            for t in valid_trials
        ]
        pareto = ParetoFrontier.extract(pareto_inputs)

        total_steps = sum(t.current_step for t in all_trials)
        fifo_steps = max(1, len(valid_trials) * max_t)
        speedup = fifo_steps / max(1, total_steps)

        return ArenaResult(
            scheduler_name=type(self.scheduler).__name__,
            sampler_name=type(self.sampler).__name__,
            backend=self.backend,
            best_trial=best_trial,
            trials=all_trials,
            pareto_frontier=pareto,
            total_gpu_steps=total_steps,
            total_wall_time_ms=round(wall_ms, 2),
            oom_rejected_count=oom_rejected,
            scheduler_summary=self.scheduler.summary(),
            fifo_baseline_steps=fifo_steps,
            compute_speedup_vs_fifo=round(speedup, 3),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ray-pattern ASHA LoRA Tuning Arena")
    parser.add_argument("--worker-id", default="local-driver")
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--num-samples", type=int, default=18)
    parser.add_argument("--max-t", type=int, default=27)
    parser.add_argument("--backend", choices=["pytorch", "replay"], default="replay")
    args = parser.parse_args()

    node = GPUNodeSpec(
        node_id=f"{args.worker_id}-node",
        gpu_type="A100-80GB",
        num_gpus=args.gpus,
        vram_per_gpu_gb=80.0,
    )
    arena = DistributedTuneArena(
        cluster=ClusterResourceManager([node]),
        backend=args.backend,
    )
    res = arena.run(num_samples=args.num_samples, max_t=args.max_t)
    print(
        json.dumps(
            {
                "scheduler": res.scheduler_name,
                "best_trial_id": res.best_trial.trial_id,
                "best_val_loss": res.best_trial.best_metric,
                "total_gpu_steps": res.total_gpu_steps,
                "fifo_baseline_steps": res.fifo_baseline_steps,
                "speedup_vs_fifo": res.compute_speedup_vs_fifo,
                "pareto_count": len(res.pareto_frontier),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
