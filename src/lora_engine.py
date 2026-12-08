"""PyTorch Low-Rank Adaptation (LoRA) engine, memory estimator, and causal LM trainer."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_PROFILES: dict[str, dict[str, int]] = {
    "mini-64m": {
        "hidden_dim": 96,
        "num_layers": 2,
        "num_heads": 4,
        "intermediate_dim": 256,
        "vocab_size": 48,
        "seq_len": 24,
    },
    "mistral-7b": {
        "hidden_dim": 4096,
        "num_layers": 32,
        "num_heads": 32,
        "intermediate_dim": 14336,
        "vocab_size": 32000,
        "seq_len": 2048,
    },
    "qwen2.5-7b": {
        "hidden_dim": 3584,
        "num_layers": 28,
        "num_heads": 28,
        "intermediate_dim": 18944,
        "vocab_size": 152064,
        "seq_len": 2048,
    },
    "llama3-8b": {
        "hidden_dim": 4096,
        "num_layers": 32,
        "num_heads": 32,
        "intermediate_dim": 14336,
        "vocab_size": 128256,
        "seq_len": 2048,
    },
}

TARGET_MODULE_PRESETS: dict[str, tuple[str, ...]] = {
    "q_v": ("q_proj", "v_proj"),
    "q_k_v_o": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "q_k_v_o_mlp": (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ),
}

PRECISION_BYTES: dict[str, int] = {
    "bf16": 2,
    "fp16": 2,
    "fp32": 4,
}


@dataclass(frozen=True)
class LoRAConfig:
    """Hyperparameter configuration for a LoRA fine-tuning trial."""

    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.05
    target_modules: str = "q_k_v_o"
    use_rslora: bool = False
    lr: float = 2e-4
    weight_decay: float = 0.01
    warmup_steps: int = 2
    micro_batch_size: int = 8
    grad_accum_steps: int = 1
    world_size: int = 1
    model_profile: str = "llama3-8b"
    precision: str = "bf16"
    grad_checkpointing: bool = True

    def __post_init__(self) -> None:
        if self.rank < 1:
            raise ValueError(f"rank must be >= 1, got {self.rank}")
        if self.alpha <= 0.0:
            raise ValueError(f"alpha must be > 0, got {self.alpha}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if self.target_modules not in TARGET_MODULE_PRESETS:
            raise ValueError(f"Unknown target_modules preset: {self.target_modules}")
        if self.lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")
        if self.micro_batch_size < 1:
            raise ValueError(f"micro_batch_size must be >= 1, got {self.micro_batch_size}")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}")
        if self.world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {self.world_size}")
        if self.model_profile not in MODEL_PROFILES:
            raise ValueError(f"Unknown model_profile: {self.model_profile}")
        if self.precision not in PRECISION_BYTES:
            raise ValueError(f"Unknown precision: {self.precision}")

    @property
    def scaling(self) -> float:
        """Compute LoRA output scaling factor (standard alpha/r or rsLoRA alpha/sqrt(r))."""
        denom = math.sqrt(self.rank) if self.use_rslora else float(self.rank)
        return self.alpha / denom

    @property
    def target_module_names(self) -> tuple[str, ...]:
        return TARGET_MODULE_PRESETS[self.target_modules]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VRAMBreakdown:
    """Analytical GPU memory footprint and Ring-AllReduce communication telemetry."""

    base_params: int
    trainable_params: int
    trainable_ratio: float
    base_weights_gb: float
    lora_weights_gb: float
    optimizer_states_gb: float
    gradients_gb: float
    activations_gb: float
    nccl_buffer_gb: float
    total_vram_gb: float
    ring_allreduce_ms: float

    def fits_gpu(self, gpu_vram_gb: float, safety_margin_gb: float = 0.5) -> bool:
        return self.total_vram_gb + safety_margin_gb <= gpu_vram_gb


def _count_profile_params(config: LoRAConfig) -> tuple[int, int]:
    profile = MODEL_PROFILES[config.model_profile]
    h = profile["hidden_dim"]
    l_cnt = profile["num_layers"]
    ff = profile["intermediate_dim"]
    v = profile["vocab_size"]

    # Attention (q, k, v, o) + SwiGLU MLP (gate, up, down) + RMSNorm + Embeddings + LM head
    attn_base = 4 * h * h
    mlp_base = 3 * h * ff
    norm_base = 2 * h
    embed_base = 2 * v * h
    base_params = l_cnt * (attn_base + mlp_base + norm_base) + embed_base + h

    r = config.rank
    targets = set(config.target_module_names)
    per_layer_lora = 0
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        if proj in targets:
            per_layer_lora += r * (h + h)
    for proj in ("gate_proj", "up_proj", "down_proj"):
        if proj in targets:
            per_layer_lora += r * (h + ff)
    trainable_params = l_cnt * per_layer_lora
    return base_params, trainable_params


def estimate_lora_memory_and_comm(
    config: LoRAConfig,
    link_bandwidth_gbps: float = 400.0,
    link_latency_us: float = 5.0,
    zero_stage: int = 1,
) -> VRAMBreakdown:
    """Estimate per-GPU memory (GB) and Ring-AllReduce latency (ms) for DDP LoRA."""
    profile = MODEL_PROFILES[config.model_profile]
    h = profile["hidden_dim"]
    l_cnt = profile["num_layers"]
    n_heads = profile["num_heads"]
    s = profile["seq_len"]
    b = config.micro_batch_size
    dtype_bytes = PRECISION_BYTES[config.precision]

    base_params, trainable_params = _count_profile_params(config)
    gib = float(1024**3)

    # Zero-3 shards base params; Zero-0/1/2 replicate frozen base weights across DDP workers.
    base_shard = config.world_size if zero_stage >= 3 else 1
    opt_shard = config.world_size if zero_stage >= 1 else 1

    base_weights_gb = (base_params * dtype_bytes / base_shard) / gib
    lora_weights_gb = (trainable_params * dtype_bytes) / gib
    # AdamW keeps FP32 master weights + first moment m + second moment v = 12 bytes/param.
    optimizer_states_gb = (trainable_params * 12.0 / opt_shard) / gib
    gradients_gb = (trainable_params * 4.0) / gib

    # Transformer activation footprint: checkpointing reduces O(L) stored layer activations to O(sqrt(L)).
    per_layer_act_bytes = b * s * h * (16.0 + 2.0 * n_heads * s / max(1, h)) * dtype_bytes
    if config.grad_checkpointing:
        effective_layers = math.sqrt(float(l_cnt))
    else:
        effective_layers = float(l_cnt)
    activations_gb = (effective_layers * per_layer_act_bytes) / gib

    nccl_buffer_gb = 0.0 if config.world_size == 1 else 0.35
    total_vram_gb = (
        base_weights_gb
        + lora_weights_gb
        + optimizer_states_gb
        + gradients_gb
        + activations_gb
        + nccl_buffer_gb
    )

    if config.world_size <= 1:
        ring_allreduce_ms = 0.0
    else:
        # Ring-AllReduce communication model: T = 2 * ((P - 1) / P) * (alpha_lat + M_grad / BW)
        grad_bytes = trainable_params * dtype_bytes
        bw_bytes_per_ms = (link_bandwidth_gbps * 1e9 / 8.0) / 1000.0
        lat_ms = link_latency_us / 1000.0
        p = float(config.world_size)
        ring_allreduce_ms = 2.0 * ((p - 1.0) / p) * (lat_ms + grad_bytes / bw_bytes_per_ms)

    return VRAMBreakdown(
        base_params=base_params,
        trainable_params=trainable_params,
        trainable_ratio=trainable_params / max(1, base_params),
        base_weights_gb=round(base_weights_gb, 4),
        lora_weights_gb=round(lora_weights_gb, 6),
        optimizer_states_gb=round(optimizer_states_gb, 6),
        gradients_gb=round(gradients_gb, 6),
        activations_gb=round(activations_gb, 4),
        nccl_buffer_gb=round(nccl_buffer_gb, 4),
        total_vram_gb=round(total_vram_gb, 4),
        ring_allreduce_ms=round(ring_allreduce_ms, 4),
    )


class LoRALinear(nn.Module):
    """Frozen linear base layer augmented with trainable low-rank matrices B * A."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        use_rslora: bool = False,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.use_rslora = use_rslora
        self.scaling = alpha / math.sqrt(rank) if use_rslora else alpha / float(rank)

        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.lora_drop = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.merged = False

    def delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling

    @torch.no_grad()
    def merge_weights(self) -> None:
        """Fold LoRA delta into base weights for zero-latency inference."""
        if not self.merged:
            self.base.weight.add_(self.delta_weight())
            self.merged = True

    @torch.no_grad()
    def unmerge_weights(self) -> None:
        """Restore exact frozen base weights by subtracting folded LoRA delta."""
        if self.merged:
            self.base.weight.sub_(self.delta_weight())
            self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if self.merged:
            return base_out
        dropped = self.lora_drop(x)
        lora_out = F.linear(F.linear(dropped, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out


def _make_proj(
    in_dim: int,
    out_dim: int,
    name: str,
    config: LoRAConfig,
) -> nn.Module:
    if name in config.target_module_names:
        return LoRALinear(
            in_features=in_dim,
            out_features=out_dim,
            rank=config.rank,
            alpha=config.alpha,
            dropout=config.dropout,
            use_rslora=config.use_rslora,
            bias=False,
        )
    layer = nn.Linear(in_dim, out_dim, bias=False)
    layer.weight.requires_grad_(False)
    return layer


class CausalSelfAttentionWithLoRA(nn.Module):
    """Multi-head causal self-attention with selective LoRA adapters."""

    def __init__(self, hidden_dim: int, num_heads: int, config: LoRAConfig) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.q_proj = _make_proj(hidden_dim, hidden_dim, "q_proj", config)
        self.k_proj = _make_proj(hidden_dim, hidden_dim, "k_proj", config)
        self.v_proj = _make_proj(hidden_dim, hidden_dim, "v_proj", config)
        self.o_proj = _make_proj(hidden_dim, hidden_dim, "o_proj", config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.o_proj(out)


class LoRAMLPBlock(nn.Module):
    """SwiGLU-style feed-forward block with selective LoRA projection adapters."""

    def __init__(self, hidden_dim: int, intermediate_dim: int, config: LoRAConfig) -> None:
        super().__init__()
        self.gate_proj = _make_proj(hidden_dim, intermediate_dim, "gate_proj", config)
        self.up_proj = _make_proj(hidden_dim, intermediate_dim, "up_proj", config)
        self.down_proj = _make_proj(intermediate_dim, hidden_dim, "down_proj", config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LoRATransformerBlock(nn.Module):
    """Pre-norm causal transformer decoder block."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        intermediate_dim: int,
        config: LoRAConfig,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        for p in (*self.norm1.parameters(), *self.norm2.parameters()):
            p.requires_grad_(False)
        self.attn = CausalSelfAttentionWithLoRA(hidden_dim, num_heads, config)
        self.mlp = LoRAMLPBlock(hidden_dim, intermediate_dim, config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class MiniCausalLM(nn.Module):
    """Compact causal language model for real CPU/GPU PyTorch LoRA optimization."""

    def __init__(
        self,
        config: LoRAConfig,
        vocab_size: int = 48,
        hidden_dim: int = 96,
        num_layers: int = 2,
        num_heads: int = 4,
        intermediate_dim: int = 256,
        max_seq_len: int = 32,
        base_seed: int = 1337,
    ) -> None:
        super().__init__()
        # Seed base initialization independently of LoRA hyperparameters so every trial shares W_0.
        torch.manual_seed(base_seed)
        self.config = config
        self.vocab_size = vocab_size
        self.token_emb = nn.Embedding(vocab_size, hidden_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, max_seq_len, hidden_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [
                LoRATransformerBlock(hidden_dim, num_heads, intermediate_dim, config)
                for _ in range(num_layers)
            ]
        )
        self.norm_f = nn.LayerNorm(hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

        for mod in (self.token_emb, self.norm_f, self.lm_head):
            for p in mod.parameters():
                p.requires_grad_(False)
        self.pos_emb.requires_grad_(False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, seq_len = input_ids.shape
        x = self.token_emb(input_ids) + self.pos_emb[:, :seq_len, :]
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.norm_f(x))

    def parameter_telemetry(self) -> dict[str, float]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_params": float(total),
            "trainable_params": float(trainable),
            "trainable_ratio": trainable / max(1, total),
        }

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            name: param.detach().clone()
            for name, param in self.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def load_lora_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        named = dict(self.named_parameters())
        for key, tensor in state.items():
            if key not in named:
                raise KeyError(f"Missing LoRA parameter in target model: {key}")
            named[key].copy_(tensor)


def generate_deterministic_corpus(
    seed: int = 42,
    vocab_size: int = 48,
    seq_len: int = 24,
    num_sequences: int = 48,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a deterministic structured token corpus with learnable Markov grammar."""
    gen = torch.Generator().manual_seed(seed)
    sequences = torch.zeros((num_sequences, seq_len), dtype=torch.long)

    # Deterministic 2-step cyclic modular grammar mixed with local context jumps.
    for row in range(num_sequences):
        t0 = int(torch.randint(0, vocab_size, (1,), generator=gen).item())
        t1 = (t0 * 3 + 5) % vocab_size
        sequences[row, 0] = t0
        sequences[row, 1] = t1
        for col in range(2, seq_len):
            noise = int(torch.randint(0, 10, (1,), generator=gen).item())
            if noise == 0:
                nxt = (int(sequences[row, col - 1]) + 7) % vocab_size
            else:
                nxt = (int(sequences[row, col - 1]) * 2 + int(sequences[row, col - 2]) + 1) % vocab_size
            sequences[row, col] = nxt

    split = max(4, int(num_sequences * 0.75))
    return sequences[:split], sequences[split:]


class PyTorchLoRATrainable:
    """Stateful Ray-compatible Trainable running real PyTorch LoRA optimization steps."""

    def __init__(
        self,
        config: LoRAConfig,
        seed: int = 42,
        total_steps: int = 27,
        batches_per_step: int = 2,
        base_seed: int = 1337,
        link_bandwidth_gbps: float = 400.0,
    ) -> None:
        self.config = config
        self.seed = seed
        self.total_steps = total_steps
        self.batches_per_step = batches_per_step
        self.current_step = 0

        mini = MODEL_PROFILES["mini-64m"]
        self.train_tokens, self.val_tokens = generate_deterministic_corpus(
            seed=base_seed,
            vocab_size=mini["vocab_size"],
            seq_len=mini["seq_len"],
            num_sequences=48,
        )

        # Ensure LoRA Kaiming A init is deterministic per trial seed while base W_0 is shared.
        torch.manual_seed(seed)
        self.model = MiniCausalLM(
            config=config,
            vocab_size=mini["vocab_size"],
            hidden_dim=mini["hidden_dim"],
            num_layers=mini["num_layers"],
            num_heads=mini["num_heads"],
            intermediate_dim=mini["intermediate_dim"],
            max_seq_len=mini["seq_len"],
            base_seed=base_seed,
        )
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable_params:
            raise ValueError("No trainable LoRA parameters found in MiniCausalLM")

        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        self.vram_telemetry = estimate_lora_memory_and_comm(
            config=config,
            link_bandwidth_gbps=link_bandwidth_gbps,
        )
        self._batch_rng = torch.Generator().manual_seed(seed + 99)

    def _compute_lr(self, step_idx: int) -> float:
        warmup = max(1, self.config.warmup_steps)
        if step_idx <= warmup:
            return self.config.lr * (step_idx / float(warmup))
        progress = min(
            1.0,
            (step_idx - warmup) / float(max(1, self.total_steps - warmup)),
        )
        return self.config.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))

    def evaluate_validation(self) -> float:
        self.model.eval()
        with torch.no_grad():
            inputs = self.val_tokens[:, :-1]
            targets = self.val_tokens[:, 1:]
            logits = self.model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
            return float(loss.item())

    def step(self) -> dict[str, Any]:
        """Execute one ASHA training step (epoch/unit) and return metrics."""
        t0 = time.perf_counter()
        self.current_step += 1
        scheduled_lr = self._compute_lr(self.current_step)
        for group in self.optimizer.param_groups:
            group["lr"] = scheduled_lr

        self.model.train()
        train_losses: list[float] = []
        last_grad_norm = 0.0
        n_train = self.train_tokens.size(0)
        bsz = min(self.config.micro_batch_size, n_train)

        for _ in range(self.batches_per_step):
            idx = torch.randint(0, n_train, (bsz,), generator=self._batch_rng)
            batch = self.train_tokens[idx]
            inputs = batch[:, :-1]
            targets = batch[:, 1:]

            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad],
                max_norm=1.0,
            )
            last_grad_norm = float(grad_norm.item())
            self.optimizer.step()
            train_losses.append(float(loss.item()))

        val_loss = self.evaluate_validation()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        telemetry = self.model.parameter_telemetry()

        return {
            "training_iteration": self.current_step,
            "train_loss": round(sum(train_losses) / len(train_losses), 6),
            "val_loss": round(val_loss, 6),
            "perplexity": round(math.exp(min(20.0, val_loss)), 4),
            "lr": scheduled_lr,
            "grad_norm": round(last_grad_norm, 6),
            "trainable_ratio": round(telemetry["trainable_ratio"], 6),
            "peak_vram_gb": self.vram_telemetry.total_vram_gb,
            "comm_overhead_ms": self.vram_telemetry.ring_allreduce_ms,
            "step_wall_ms": round(elapsed_ms + self.vram_telemetry.ring_allreduce_ms, 3),
        }

    def save_checkpoint(self) -> dict[str, Any]:
        return {
            "current_step": self.current_step,
            "lora_state": self.model.lora_state_dict(),
            "optimizer_state": copy.deepcopy(self.optimizer.state_dict()),
            "batch_rng_state": self._batch_rng.get_state().clone(),
        }

    def load_checkpoint(self, ckpt: dict[str, Any]) -> None:
        self.current_step = int(ckpt["current_step"])
        self.model.load_lora_state_dict(ckpt["lora_state"])
        self.optimizer.load_state_dict(copy.deepcopy(ckpt["optimizer_state"]))
        self._batch_rng.set_state(ckpt["batch_rng_state"].clone())
