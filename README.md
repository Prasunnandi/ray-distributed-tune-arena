# Ray Distributed Tune Arena

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)
![Scheduler](https://img.shields.io/badge/ASHA-Async%20Successive%20Halving-0284C7)
![FastAPI](https://img.shields.io/badge/FastAPI-Control%20Plane-009688?logo=fastapi&logoColor=white)

Distributed Multi-GPU Hyperparameter Optimization & LoRA Fine-Tuning Orchestrator built around a **Ray-pattern ASHA scheduler**, **Tree-structured Parzen Estimator (TPE)** sampler, **PyTorch Low-Rank Adaptation (`LoRALinear`) engine**, **NVLink/PCIe PlacementGroup resource manager**, and **FastAPI control plane**.

---

## Architecture

```text
                       +--------------------------------------+
                       |      FastAPI Control Plane           |
                       |  /experiments  /replay-benchmark     |
                       +------------------+-------------------+
                                          |
                                          v
+---------------------+   suggest(l/g)   +-----------------------------------+
|  TPE / Pareto       |<---------------->|   DistributedTuneArena            |
|  Hyperopt Sampler   |                  |   (Trial Lifecycle & Checkpoints) |
+---------------------+                  +--------+----------------+---------+
                                                  |                |
                          on_trial_result(step)   v                v  allocate(world_size, vram)
                       +-----------------------------+   +------------------------------+
                       |       ASHAScheduler         |   |   ClusterResourceManager     |
                       | Rungs: [1, 3, 9, 27] eta=3  |   |  node-a100-0 (4x80GB NVLink) |
                       | Non-blocking top-1/eta gate |   |  node-l4-1   (4x24GB PCIe)   |
                       +--------------+--------------+   +--------------+---------------+
                                      |                                 |
                                      +----------------+----------------+
                                                       | ObjectRef / ray_wait
                                                       v
                         +-----------------------------------------------------------+
                         |  Actor Worker Pool (@ray.remote PlacementGroup workers)   |
                         |  +-------------------------+  +------------------------+  |
                         |  | PyTorchLoRATrainable    |  | TraceReplayTrainable   |  |
                         |  | MiniCausalLM + AdamW    |  | Deterministic k-NN     |  |
                         |  | W_0 + (alpha/r) B A     |  | LLaMA3/Qwen2.5/Mistral |  |
                         |  +-------------------------+  +------------------------+  |
                         +-----------------------------------------------------------+
```

---

## Mathematical Formulations

### 1. Low-Rank Adaptation (LoRA & rsLoRA)
For a frozen pre-trained linear projection $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, LoRA constrains the weight update to a rank-$r$ factorization ($r \ll \min(d_{\text{in}}, d_{\text{out}})$):

$$
h = W_0 x + \gamma \cdot B A x, \qquad A \in \mathbb{R}^{r \times d_{\text{in}}}, \; B \in \mathbb{R}^{d_{\text{out}} \times r}
$$

where $B$ is initialized to zero and $A \sim \text{KaimingUniform}$, ensuring exact zero perturbation at step $t=0$. Standard LoRA sets $\gamma = \frac{\alpha}{r}$, while rank-stabilized LoRA (`use_rslora=True`) uses $\gamma = \frac{\alpha}{\sqrt{r}}$ to preserve gradient variance at high ranks.

### 2. Multi-GPU VRAM & Ring-AllReduce Communication Model
Per-GPU memory consumption combines frozen base weights, adapter tensors, FP32 AdamW optimizer states ($12$ bytes per trainable parameter for master weight, $m$, and $v$), checkpointed activations, and NCCL buffers:

$$
M_{\text{GPU}} = \frac{P_{\text{base}} b_{\text{dtype}}}{Z_{\text{base}}} + P_{\text{lora}} \left(b_{\text{dtype}} + \frac{12}{Z_{\text{opt}}} + 4\right) + M_{\text{act}}(B_{\mu}, S, \sqrt{L}) + M_{\text{NCCL}}
$$

For $P = \text{world\_size} > 1$, synchronous gradient averaging across an interconnect with bandwidth $B_{\text{link}}$ and latency $\alpha_{\text{lat}}$ incurs Ring-AllReduce time:

$$
T_{\text{comm}} = 2 \cdot \frac{P - 1}{P} \left(\alpha_{\text{lat}} + \frac{P_{\text{lora}} \cdot b_{\text{dtype}}}{B_{\text{link}}}\right)
$$

### 3. Asynchronous Successive Halving (ASHA)
Given minimum budget $r_0$ (`grace_period`), reduction factor $\eta$, and maximum epochs $R_{\max}$ (`max_t`), ASHA defines rung milestones:

$$
r_k = r_0 \cdot \eta^k \le R_{\max}, \qquad k \in \{0, 1, \dots, \lfloor \log_\eta(R_{\max}/r_0) \rfloor\}
$$

Whenever a trial reaches rung $r_k$ with metric $v$, it is promoted asynchronously without waiting for slower stragglers whenever $n_k \ge \eta$ and $v$ lies within the top $1/\eta$ quantile of recorded completions at rung $r_k$.

### 4. Tree-structured Parzen Estimator (TPE)
Observed feasible trials are partitioned at quantile $\gamma = 0.25$ into $l(x)$ (top configurations) and $g(x)$ (remainder), maximizing Expected Improvement via the density ratio:

$$
x^* = \arg\max_{x \in \mathcal{C}} \sum_{d} \left( \log p_{\text{good}}(x_d) - \log p_{\text{bad}}(x_d) \right)
$$

---

## Benchmark Dataset Schema (`data/lora_benchmark_traces.json`)

The trace fixture contains **54 deterministic LoRA hyperparameter trajectories** across `llama3-8b`, `qwen2.5-7b`, and `mistral-7b` profiles:

| Field | Type | Description |
| :--- | :--- | :--- |
| `trace_id` | `string` | Unique deterministic benchmark trace identifier |
| `model_profile` | `string` | Base architecture (`llama3-8b`, `qwen2.5-7b`, `mistral-7b`) |
| `rank`, `alpha`, `use_rslora` | `int, float, bool` | Low-rank dimension and scaling mode |
| `lr`, `dropout`, `weight_decay` | `float` | Optimization and regularization hyperparameters |
| `target_modules` | `string` | Projection preset (`q_v`, `q_k_v_o`, `q_k_v_o_mlp`) |
| `world_size`, `gpu_type` | `int, string` | Multi-GPU allocation and target accelerator |
| `peak_vram_gb`, `comm_overhead_ms` | `float` | Analytical per-GPU VRAM and Ring-AllReduce latency |
| `rung_val_loss` | `object` | Validation loss trajectory at ASHA rungs `1, 3, 9, 27` |

---

## Quickstart

```bash
pip install -r requirements.txt

# Run automated verification suite (PyTorch LoRA, ASHA invariants, TPE, API)
python -B -m unittest discover -s tests -v

# Execute local ASHA replay benchmark CLI
python -B -m src.asha_scheduler --backend replay --num-samples 24 --max-t 27

# Start FastAPI control plane
uvicorn src.api:app --host 0.0.0.0 --port 8080
```

Or via Docker Compose:

```bash
docker compose up --build
```

---

## Benchmark Summary

On the 54-trace LoRA fine-tuning benchmark (`rungs=[1, 3, 9, 27]`, $\eta=3$, `A100-80GB` + `L4-24GB` cluster):

- **ASHA vs. FIFO Compute Efficiency**: Eliminates poorly performing learning rates (`lr >= 8e-4` / `lr <= 1e-5`) and low-rank plateaus at rung `1` and rung `3`, achieving **> 2.2x GPU-step reduction** over FIFO while recovering near-oracle validation loss.
- **OOM Pre-check Guard**: Automatically rejects configurations exceeding node GPU VRAM (e.g., `llama3-8b` `micro_batch_size=16` on `L4-24GB`) prior to GPU leasing.
- **TPE vs. Random Sampling**: Gaussian KDE density-ratio surrogate focuses draws around optimal `lr ~ [1.5e-4, 3e-4]`, `rank in {16, 32}`, and `q_k_v_o_mlp` adapters.
