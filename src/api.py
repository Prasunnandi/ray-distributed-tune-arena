"""FastAPI control plane for Ray-pattern ASHA LoRA tuning and cluster telemetry."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.asha_scheduler import (
    ASHAScheduler,
    ClusterResourceManager,
    DistributedTuneArena,
    FIFOScheduler,
    GPUNodeSpec,
    MedianStoppingScheduler,
)
from src.lora_engine import LoRAConfig, estimate_lora_memory_and_comm
from src.search_space import RandomSampler, TPESampler, default_lora_search_space

app = FastAPI(
    title="Ray Distributed Tune Arena",
    description="Distributed Multi-GPU Hyperparameter & LoRA ASHA Orchestrator",
    version="1.0.0",
)


class MemoryEstimateRequest(BaseModel):
    rank: int = Field(default=16, ge=1, le=256)
    alpha: float = Field(default=32.0, gt=0.0)
    target_modules: Literal["q_v", "q_k_v_o", "q_k_v_o_mlp"] = "q_k_v_o"
    micro_batch_size: int = Field(default=8, ge=1, le=128)
    world_size: int = Field(default=2, ge=1, le=64)
    model_profile: Literal["mini-64m", "mistral-7b", "qwen2.5-7b", "llama3-8b"] = "llama3-8b"
    precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    grad_checkpointing: bool = True
    link_bandwidth_gbps: float = Field(default=400.0, gt=0.0)
    link_latency_us: float = Field(default=5.0, ge=0.0)


class ExperimentRequest(BaseModel):
    num_samples: int = Field(default=18, ge=3, le=100)
    max_t: int = Field(default=27, ge=3, le=81)
    grace_period: int = Field(default=1, ge=1, le=9)
    reduction_factor: int = Field(default=3, ge=2, le=5)
    scheduler: Literal["asha", "fifo", "median"] = "asha"
    sampler: Literal["tpe", "random"] = "tpe"
    backend: Literal["pytorch", "replay"] = "replay"
    model_profile: Literal["mini-64m", "mistral-7b", "qwen2.5-7b", "llama3-8b"] = "llama3-8b"
    seed: int = 42


class ReplayBenchmarkRequest(BaseModel):
    max_trials: int = Field(default=36, ge=6, le=60)
    reduction_factor: int = Field(default=3, ge=2, le=4)
    grace_period: int = Field(default=1, ge=1, le=3)
    max_t: int = Field(default=27, ge=9, le=27)
    seed: int = 42


def _default_cluster() -> ClusterResourceManager:
    return ClusterResourceManager(
        [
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
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "ray-distributed-tune-arena"}


@app.get("/api/v1/cluster/topology")
def cluster_topology() -> dict[str, Any]:
    return _default_cluster().topology_snapshot()


@app.post("/api/v1/lora/estimate-memory")
def estimate_memory(req: MemoryEstimateRequest) -> dict[str, Any]:
    cfg = LoRAConfig(
        rank=req.rank,
        alpha=req.alpha,
        target_modules=req.target_modules,
        micro_batch_size=req.micro_batch_size,
        world_size=req.world_size,
        model_profile=req.model_profile,
        precision=req.precision,
        grad_checkpointing=req.grad_checkpointing,
    )
    breakdown = estimate_lora_memory_and_comm(
        cfg,
        link_bandwidth_gbps=req.link_bandwidth_gbps,
        link_latency_us=req.link_latency_us,
    )
    return {
        "base_params": breakdown.base_params,
        "trainable_params": breakdown.trainable_params,
        "trainable_ratio": round(breakdown.trainable_ratio, 6),
        "base_weights_gb": breakdown.base_weights_gb,
        "lora_weights_gb": breakdown.lora_weights_gb,
        "optimizer_states_gb": breakdown.optimizer_states_gb,
        "gradients_gb": breakdown.gradients_gb,
        "activations_gb": breakdown.activations_gb,
        "nccl_buffer_gb": breakdown.nccl_buffer_gb,
        "total_vram_gb": breakdown.total_vram_gb,
        "ring_allreduce_ms": breakdown.ring_allreduce_ms,
        "fits_l4_24gb": breakdown.fits_gpu(24.0),
        "fits_a100_80gb": breakdown.fits_gpu(80.0),
    }


@app.post("/api/v1/experiments")
def run_experiment(req: ExperimentRequest) -> dict[str, Any]:
    space = default_lora_search_space(include_topology=False)
    sampler = TPESampler(space, mode="min") if req.sampler == "tpe" else RandomSampler(space)
    if req.scheduler == "asha":
        scheduler = ASHAScheduler(
            metric="val_loss",
            mode="min",
            max_t=req.max_t,
            grace_period=req.grace_period,
            reduction_factor=req.reduction_factor,
        )
    elif req.scheduler == "median":
        scheduler = MedianStoppingScheduler(metric="val_loss", mode="min", max_t=req.max_t)
    else:
        scheduler = FIFOScheduler(max_t=req.max_t)

    arena = DistributedTuneArena(
        search_space=space,
        cluster=_default_cluster(),
        scheduler=scheduler,
        sampler=sampler,
        backend=req.backend,
        model_profile=req.model_profile,
        seed=req.seed,
    )
    res = arena.run(num_samples=req.num_samples, max_t=req.max_t)
    return {
        "scheduler": res.scheduler_name,
        "sampler": res.sampler_name,
        "backend": res.backend,
        "best_trial": {
            "trial_id": res.best_trial.trial_id,
            "best_val_loss": res.best_trial.best_metric,
            "steps_completed": res.best_trial.current_step,
            "peak_vram_gb": res.best_trial.peak_vram_gb,
            "config": res.best_trial.config,
        },
        "total_gpu_steps": res.total_gpu_steps,
        "fifo_baseline_steps": res.fifo_baseline_steps,
        "compute_speedup_vs_fifo": res.compute_speedup_vs_fifo,
        "oom_rejected_count": res.oom_rejected_count,
        "total_wall_time_ms": res.total_wall_time_ms,
        "pareto_frontier": [
            {
                "trial_id": p.trial_id,
                "val_loss": p.val_loss,
                "peak_vram_gb": p.peak_vram_gb,
                "step_wall_ms": p.step_wall_ms,
                "config": p.config,
            }
            for p in res.pareto_frontier
        ],
        "scheduler_summary": res.scheduler_summary,
    }


@app.post("/api/v1/replay-benchmark")
def replay_benchmark(req: ReplayBenchmarkRequest) -> dict[str, Any]:
    """Compare ASHA vs MedianStopping vs FIFO across fixed deterministic LoRA traces."""
    probe = DistributedTuneArena(backend="replay", seed=req.seed)
    traces = probe.traces[: req.max_trials]
    fixed_configs = [
        {
            "rank": tr["rank"],
            "alpha": tr["alpha"],
            "lr": tr["lr"],
            "dropout": tr["dropout"],
            "weight_decay": tr["weight_decay"],
            "target_modules": tr["target_modules"],
            "use_rslora": tr["use_rslora"],
            "micro_batch_size": tr["micro_batch_size"],
            "world_size": tr["world_size"],
            "model_profile": tr["model_profile"],
        }
        for tr in traces
    ]
    oracle_best = min(float(tr["rung_val_loss"][str(req.max_t)]) for tr in traces)

    results: dict[str, Any] = {}
    for name, sched in (
        (
            "asha",
            ASHAScheduler(
                max_t=req.max_t,
                grace_period=req.grace_period,
                reduction_factor=req.reduction_factor,
            ),
        ),
        ("median", MedianStoppingScheduler(max_t=req.max_t)),
        ("fifo", FIFOScheduler(max_t=req.max_t)),
    ):
        arena = DistributedTuneArena(
            cluster=_default_cluster(),
            scheduler=sched,
            backend="replay",
            seed=req.seed,
        )
        res = arena.run(fixed_configs=fixed_configs, max_t=req.max_t)
        results[name] = {
            "best_val_loss": res.best_trial.best_metric,
            "regret_vs_oracle": round(res.best_trial.best_metric - oracle_best, 6),
            "total_gpu_steps": res.total_gpu_steps,
            "compute_speedup_vs_fifo": res.compute_speedup_vs_fifo,
            "oom_rejected_count": res.oom_rejected_count,
            "wall_time_ms": res.total_wall_time_ms,
        }

    return {
        "num_traces": len(traces),
        "oracle_best_val_loss": oracle_best,
        "schedulers": results,
    }
