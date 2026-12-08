"""Hyperparameter search spaces, Tree-structured Parzen Estimator (TPE), and Pareto archive."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


class HyperparamDomain(ABC):
    """Base hyperparameter distribution supporting sampling and [0, 1] normalization."""

    @abstractmethod
    def sample(self, rng: np.random.Generator) -> Any:
        raise NotImplementedError

    @abstractmethod
    def to_unit(self, value: Any) -> float:
        raise NotImplementedError

    @abstractmethod
    def from_unit(self, u: float) -> Any:
        raise NotImplementedError


@dataclass(frozen=True)
class Uniform(HyperparamDomain):
    low: float
    high: float

    def __post_init__(self) -> None:
        if self.high <= self.low:
            raise ValueError("Uniform requires high > low")

    def sample(self, rng: np.random.Generator) -> float:
        return float(rng.uniform(self.low, self.high))

    def to_unit(self, value: float) -> float:
        return float(np.clip((float(value) - self.low) / (self.high - self.low), 0.0, 1.0))

    def from_unit(self, u: float) -> float:
        return float(self.low + np.clip(u, 0.0, 1.0) * (self.high - self.low))


@dataclass(frozen=True)
class LogUniform(HyperparamDomain):
    low: float
    high: float

    def __post_init__(self) -> None:
        if self.low <= 0.0 or self.high <= self.low:
            raise ValueError("LogUniform requires 0 < low < high")

    def sample(self, rng: np.random.Generator) -> float:
        log_val = rng.uniform(math.log(self.low), math.log(self.high))
        return float(math.exp(log_val))

    def to_unit(self, value: float) -> float:
        val = max(self.low, min(self.high, float(value)))
        return (math.log(val) - math.log(self.low)) / (math.log(self.high) - math.log(self.low))

    def from_unit(self, u: float) -> float:
        u_c = float(np.clip(u, 0.0, 1.0))
        return math.exp(math.log(self.low) + u_c * (math.log(self.high) - math.log(self.low)))


@dataclass(frozen=True)
class QIntLogUniform(HyperparamDomain):
    low: int
    high: int
    q: int = 1

    def __post_init__(self) -> None:
        if self.low <= 0 or self.high < self.low or self.q < 1:
            raise ValueError("QIntLogUniform requires 0 < low <= high and q >= 1")

    def sample(self, rng: np.random.Generator) -> int:
        u = float(rng.uniform(0.0, 1.0))
        return self.from_unit(u)

    def to_unit(self, value: int) -> float:
        val = max(self.low, min(self.high, int(value)))
        if self.high == self.low:
            return 0.5
        return (math.log(val) - math.log(self.low)) / (math.log(self.high) - math.log(self.low))

    def from_unit(self, u: float) -> int:
        u_c = float(np.clip(u, 0.0, 1.0))
        raw = math.exp(math.log(self.low) + u_c * (math.log(self.high) - math.log(self.low)))
        quantized = int(round(raw / self.q) * self.q)
        return max(self.low, min(self.high, quantized))


@dataclass(frozen=True)
class Choice(HyperparamDomain):
    options: tuple[Any, ...]

    def __post_init__(self) -> None:
        if not self.options:
            raise ValueError("Choice options cannot be empty")

    def sample(self, rng: np.random.Generator) -> Any:
        idx = int(rng.integers(0, len(self.options)))
        return self.options[idx]

    def to_unit(self, value: Any) -> float:
        idx = self.options.index(value)
        if len(self.options) == 1:
            return 0.5
        return idx / float(len(self.options) - 1)

    def from_unit(self, u: float) -> Any:
        idx = int(round(float(np.clip(u, 0.0, 1.0)) * (len(self.options) - 1)))
        return self.options[idx]


class SearchSpace:
    """Named collection of hyperparameter distributions."""

    def __init__(self, domains: dict[str, HyperparamDomain] | None = None) -> None:
        self.domains: dict[str, HyperparamDomain] = dict(domains or {})

    def add(self, name: str, domain: HyperparamDomain) -> "SearchSpace":
        self.domains[name] = domain
        return self

    def sample(self, rng: np.random.Generator) -> dict[str, Any]:
        return {name: dom.sample(rng) for name, dom in self.domains.items()}

    def to_vector(self, config: dict[str, Any]) -> np.ndarray:
        return np.array(
            [dom.to_unit(config[name]) for name, dom in self.domains.items()],
            dtype=np.float64,
        )

    def names(self) -> list[str]:
        return list(self.domains.keys())


def default_lora_search_space(include_topology: bool = False) -> SearchSpace:
    """Create standard Ray Tune LoRA hyperparameter space."""
    space = SearchSpace(
        {
            "rank": Choice((4, 8, 16, 32, 64)),
            "alpha_ratio": Choice((1.0, 2.0)),
            "lr": LogUniform(1e-5, 1e-3),
            "dropout": Choice((0.0, 0.05, 0.1)),
            "weight_decay": LogUniform(1e-4, 1e-1),
            "target_modules": Choice(("q_v", "q_k_v_o", "q_k_v_o_mlp")),
            "use_rslora": Choice((False, True)),
            "micro_batch_size": Choice((4, 8, 16)),
        }
    )
    if include_topology:
        space.add("world_size", Choice((1, 2, 4)))
    return space


@dataclass
class TrialObservation:
    config: dict[str, Any]
    metric: float
    step: int
    feasible: bool = True
    vram_gb: float = 0.0


class BaseSampler(ABC):
    @abstractmethod
    def observe(self, obs: TrialObservation) -> None:
        raise NotImplementedError

    @abstractmethod
    def suggest(self, rng: np.random.Generator) -> dict[str, Any]:
        raise NotImplementedError


class RandomSampler(BaseSampler):
    """Uniform / log-uniform baseline sampler."""

    def __init__(self, space: SearchSpace) -> None:
        self.space = space
        self.observations: list[TrialObservation] = []

    def observe(self, obs: TrialObservation) -> None:
        self.observations.append(obs)

    def suggest(self, rng: np.random.Generator) -> dict[str, Any]:
        return self.space.sample(rng)


class TPESampler(BaseSampler):
    """Tree-structured Parzen Estimator (Bergstra et al.) maximizing l(x) / g(x)."""

    def __init__(
        self,
        space: SearchSpace,
        mode: str = "min",
        gamma: float = 0.25,
        n_startup_trials: int = 8,
        n_ei_candidates: int = 64,
        prior_weight: float = 1.0,
    ) -> None:
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode}")
        if not (0.05 <= gamma <= 0.5):
            raise ValueError(f"gamma must be in [0.05, 0.5], got {gamma}")
        self.space = space
        self.mode = mode
        self.gamma = gamma
        self.n_startup_trials = n_startup_trials
        self.n_ei_candidates = n_ei_candidates
        self.prior_weight = prior_weight
        self.observations: list[TrialObservation] = []

    def observe(self, obs: TrialObservation) -> None:
        self.observations.append(obs)

    @staticmethod
    def _kde_log_pdf(x: float, samples: np.ndarray) -> float:
        n = len(samples)
        if n == 0:
            return 0.0
        std = float(np.std(samples)) if n > 1 else 0.15
        bw = max(0.04, min(0.25, 1.06 * max(std, 0.03) * (n ** -0.2)))
        diffs = (x - samples) / bw
        kernels = np.exp(-0.5 * diffs * diffs) / (bw * math.sqrt(2.0 * math.pi))
        # Mix with uniform prior on [0, 1] to prevent density collapse in sparse tails.
        density = 0.95 * float(np.mean(kernels)) + 0.05
        return math.log(max(density, 1e-9))

    @staticmethod
    def _categorical_log_prob(
        value: Any,
        observed_vals: Sequence[Any],
        options: tuple[Any, ...],
        alpha_prior: float,
    ) -> float:
        k = len(options)
        count = sum(1 for v in observed_vals if v == value)
        prob = (count + alpha_prior) / (len(observed_vals) + k * alpha_prior)
        return math.log(max(prob, 1e-9))

    def _split_observations(self) -> tuple[list[TrialObservation], list[TrialObservation]]:
        feasible = [o for o in self.observations if o.feasible and math.isfinite(o.metric)]
        pool = feasible if len(feasible) >= 4 else list(self.observations)
        ordered = sorted(
            pool,
            key=lambda o: o.metric,
            reverse=(self.mode == "max"),
        )
        n_good = max(2, int(math.floor(self.gamma * len(ordered))))
        n_good = min(n_good, len(ordered) - 2)
        return ordered[:n_good], ordered[n_good:]

    def _score_candidate(
        self,
        cand: dict[str, Any],
        good: list[TrialObservation],
        bad: list[TrialObservation],
    ) -> float:
        score = 0.0
        for name, dom in self.space.domains.items():
            if isinstance(dom, Choice):
                good_vals = [o.config[name] for o in good]
                bad_vals = [o.config[name] for o in bad]
                lp_g = self._categorical_log_prob(cand[name], good_vals, dom.options, self.prior_weight)
                lp_b = self._categorical_log_prob(cand[name], bad_vals, dom.options, self.prior_weight)
            else:
                good_u = np.array([dom.to_unit(o.config[name]) for o in good], dtype=np.float64)
                bad_u = np.array([dom.to_unit(o.config[name]) for o in bad], dtype=np.float64)
                u_c = dom.to_unit(cand[name])
                lp_g = self._kde_log_pdf(u_c, good_u)
                lp_b = self._kde_log_pdf(u_c, bad_u)
            score += lp_g - lp_b
        return score

    def _sample_local_perturbation(
        self,
        anchor: dict[str, Any],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        cand = dict(anchor)
        for name, dom in self.space.domains.items():
            if isinstance(dom, Choice):
                if rng.random() < 0.20:
                    cand[name] = dom.sample(rng)
            else:
                u = dom.to_unit(anchor[name])
                u_new = float(np.clip(u + rng.normal(0.0, 0.08), 0.0, 1.0))
                cand[name] = dom.from_unit(u_new)
        return cand

    def suggest(self, rng: np.random.Generator) -> dict[str, Any]:
        if len(self.observations) < self.n_startup_trials:
            return self.space.sample(rng)

        good, bad = self._split_observations()
        candidates: list[dict[str, Any]] = []
        # Half global uniform draws, half local perturbations around top-performing trials.
        n_local = self.n_ei_candidates // 2
        for _ in range(n_local):
            anchor = good[int(rng.integers(0, len(good)))].config
            candidates.append(self._sample_local_perturbation(anchor, rng))
        for _ in range(self.n_ei_candidates - n_local):
            candidates.append(self.space.sample(rng))

        best_cand = candidates[0]
        best_ei = float("-inf")
        for cand in candidates:
            ei = self._score_candidate(cand, good, bad)
            if ei > best_ei:
                best_ei = ei
                best_cand = cand
        return best_cand


@dataclass(frozen=True)
class ParetoPoint:
    trial_id: str
    val_loss: float
    peak_vram_gb: float
    step_wall_ms: float
    config: dict[str, Any]


class ParetoFrontier:
    """Computes non-dominated multi-objective Pareto frontier (loss, VRAM, latency)."""

    @staticmethod
    def dominates(a: ParetoPoint, b: ParetoPoint) -> bool:
        not_worse = (
            a.val_loss <= b.val_loss
            and a.peak_vram_gb <= b.peak_vram_gb
            and a.step_wall_ms <= b.step_wall_ms
        )
        strictly_better = (
            a.val_loss < b.val_loss
            or a.peak_vram_gb < b.peak_vram_gb
            or a.step_wall_ms < b.step_wall_ms
        )
        return not_worse and strictly_better

    @classmethod
    def extract(cls, points: Sequence[ParetoPoint]) -> list[ParetoPoint]:
        frontier: list[ParetoPoint] = []
        for candidate in points:
            if not any(cls.dominates(other, candidate) for other in points if other is not candidate):
                frontier.append(candidate)
        return sorted(frontier, key=lambda p: p.val_loss)
