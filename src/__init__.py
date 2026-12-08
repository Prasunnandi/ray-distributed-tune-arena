"""Ray-distributed LoRA hyperparameter tuning and ASHA orchestration arena."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "MODEL_PROFILES": ("src.lora_engine", "MODEL_PROFILES"),
    "TARGET_MODULE_PRESETS": ("src.lora_engine", "TARGET_MODULE_PRESETS"),
    "LoRAConfig": ("src.lora_engine", "LoRAConfig"),
    "LoRALinear": ("src.lora_engine", "LoRALinear"),
    "MiniCausalLM": ("src.lora_engine", "MiniCausalLM"),
    "PyTorchLoRATrainable": ("src.lora_engine", "PyTorchLoRATrainable"),
    "VRAMBreakdown": ("src.lora_engine", "VRAMBreakdown"),
    "estimate_lora_memory_and_comm": ("src.lora_engine", "estimate_lora_memory_and_comm"),
    "generate_deterministic_corpus": ("src.lora_engine", "generate_deterministic_corpus"),
    "Choice": ("src.search_space", "Choice"),
    "LogUniform": ("src.search_space", "LogUniform"),
    "ParetoFrontier": ("src.search_space", "ParetoFrontier"),
    "QIntLogUniform": ("src.search_space", "QIntLogUniform"),
    "RandomSampler": ("src.search_space", "RandomSampler"),
    "SearchSpace": ("src.search_space", "SearchSpace"),
    "TPESampler": ("src.search_space", "TPESampler"),
    "TrialObservation": ("src.search_space", "TrialObservation"),
    "Uniform": ("src.search_space", "Uniform"),
    "default_lora_search_space": ("src.search_space", "default_lora_search_space"),
    "ASHAScheduler": ("src.asha_scheduler", "ASHAScheduler"),
    "ClusterResourceManager": ("src.asha_scheduler", "ClusterResourceManager"),
    "DistributedTuneArena": ("src.asha_scheduler", "DistributedTuneArena"),
    "FIFOScheduler": ("src.asha_scheduler", "FIFOScheduler"),
    "GPUNodeSpec": ("src.asha_scheduler", "GPUNodeSpec"),
    "MedianStoppingScheduler": ("src.asha_scheduler", "MedianStoppingScheduler"),
    "PlacementGroup": ("src.asha_scheduler", "PlacementGroup"),
    "Trial": ("src.asha_scheduler", "Trial"),
    "TrialStatus": ("src.asha_scheduler", "TrialStatus"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module 'src' has no attribute {name!r}")
    mod_name, attr_name = _EXPORTS[name]
    module = importlib.import_module(mod_name)
    return getattr(module, attr_name)
