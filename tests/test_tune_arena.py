"""Automated test suite for PyTorch LoRA engine, TPE search, Ray-pattern ASHA, and API."""

from __future__ import annotations

import json
import math
import time
import unittest
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient

from src.api import app
from src.asha_scheduler import (
    ASHAScheduler,
    ClusterResourceManager,
    DistributedTuneArena,
    FIFOScheduler,
    GPUNodeSpec,
    Trial,
    TrialStatus,
)
from src.lora_engine import (
    LoRAConfig,
    LoRALinear,
    PyTorchLoRATrainable,
    estimate_lora_memory_and_comm,
)
from src.search_space import (
    Choice,
    LogUniform,
    ParetoFrontier,
    ParetoPoint,
    QIntLogUniform,
    RandomSampler,
    SearchSpace,
    TPESampler,
    TrialObservation,
    Uniform,
)


class TestLoRAEngineInvariants(unittest.TestCase):
    def test_lora_linear_zero_init_identity(self) -> None:
        torch.manual_seed(0)
        layer = LoRALinear(in_features=32, out_features=16, rank=4, alpha=8.0, dropout=0.0)
        x = torch.randn(5, 32)
        y_lora = layer(x)
        y_base = layer.base(x)
        self.assertTrue(torch.allclose(y_lora, y_base, atol=1e-6))

    def test_lora_merge_unmerge_exactness(self) -> None:
        torch.manual_seed(7)
        layer = LoRALinear(in_features=24, out_features=12, rank=4, alpha=16.0, use_rslora=True)
        with torch.no_grad():
            layer.lora_B.normal_(0.0, 0.25)
        w0_before = layer.base.weight.detach().clone()
        x = torch.randn(4, 24)
        y_unmerged = layer(x)

        layer.merge_weights()
        self.assertTrue(layer.merged)
        y_merged = layer(x)
        self.assertTrue(torch.allclose(y_unmerged, y_merged, atol=1e-5))

        layer.unmerge_weights()
        self.assertFalse(layer.merged)
        self.assertTrue(torch.allclose(layer.base.weight, w0_before, atol=1e-6))

    def test_rslora_scaling_and_frozen_base(self) -> None:
        cfg_std = LoRAConfig(rank=16, alpha=32.0, use_rslora=False, model_profile="mini-64m")
        cfg_rs = LoRAConfig(rank=16, alpha=32.0, use_rslora=True, model_profile="mini-64m")
        self.assertAlmostEqual(cfg_std.scaling, 2.0, places=6)
        self.assertAlmostEqual(cfg_rs.scaling, 8.0, places=6)

        trainable = PyTorchLoRATrainable(config=cfg_std, seed=11, total_steps=10)
        frozen_before = {
            name: p.detach().clone()
            for name, p in trainable.model.named_parameters()
            if not p.requires_grad
        }
        for _ in range(4):
            trainable.step()

        for name, p in trainable.model.named_parameters():
            if not p.requires_grad:
                self.assertIsNone(p.grad)
                self.assertTrue(torch.equal(p, frozen_before[name]))

    def test_pytorch_lora_convergence_and_checkpoint_determinism(self) -> None:
        cfg = LoRAConfig(
            rank=8,
            alpha=16.0,
            lr=3e-3,
            dropout=0.0,
            target_modules="q_k_v_o_mlp",
            micro_batch_size=8,
            model_profile="mini-64m",
        )
        t1 = PyTorchLoRATrainable(config=cfg, seed=123, total_steps=16, batches_per_step=3)
        m1 = t1.step()
        first_loss = m1["val_loss"]
        for _ in range(4):
            t1.step()
        ckpt = t1.save_checkpoint()

        res_a = [t1.step() for _ in range(3)]
        self.assertLess(res_a[-1]["val_loss"], first_loss)

        t2 = PyTorchLoRATrainable(config=cfg, seed=999, total_steps=16, batches_per_step=3)
        t2.load_checkpoint(ckpt)
        res_b = [t2.step() for _ in range(3)]
        for ra, rb in zip(res_a, res_b):
            self.assertAlmostEqual(ra["val_loss"], rb["val_loss"], places=6)
            self.assertAlmostEqual(ra["train_loss"], rb["train_loss"], places=6)

    def test_vram_and_ring_allreduce_scaling(self) -> None:
        c1 = LoRAConfig(rank=16, alpha=32.0, world_size=1, model_profile="llama3-8b")
        c4 = LoRAConfig(rank=16, alpha=32.0, world_size=4, model_profile="llama3-8b")
        c4_big = LoRAConfig(rank=64, alpha=128.0, target_modules="q_k_v_o_mlp", world_size=4, model_profile="llama3-8b")

        v1 = estimate_lora_memory_and_comm(c1, link_bandwidth_gbps=600.0)
        v4_nv = estimate_lora_memory_and_comm(c4, link_bandwidth_gbps=600.0)
        v4_pcie = estimate_lora_memory_and_comm(c4, link_bandwidth_gbps=64.0)
        v4_big = estimate_lora_memory_and_comm(c4_big, link_bandwidth_gbps=64.0)

        self.assertEqual(v1.ring_allreduce_ms, 0.0)
        self.assertGreater(v4_nv.ring_allreduce_ms, 0.0)
        self.assertGreater(v4_pcie.ring_allreduce_ms, v4_nv.ring_allreduce_ms)
        self.assertGreater(v4_big.ring_allreduce_ms, v4_pcie.ring_allreduce_ms)
        self.assertGreater(v4_big.total_vram_gb, v4_pcie.total_vram_gb)


class TestSearchSpaceAndTPE(unittest.TestCase):
    def test_domain_roundtrip_and_bounds(self) -> None:
        rng = np.random.default_rng(7)
        u = Uniform(-1.0, 3.0)
        lu = LogUniform(1e-5, 1e-2)
        qlu = QIntLogUniform(4, 64, q=4)
        ch = Choice(("q_v", "q_k_v_o", "q_k_v_o_mlp"))

        for _ in range(25):
            v_u = u.sample(rng)
            self.assertGreaterEqual(v_u, -1.0)
            self.assertLessEqual(v_u, 3.0)
            self.assertAlmostEqual(u.from_unit(u.to_unit(v_u)), v_u, places=6)

            v_lu = lu.sample(rng)
            self.assertGreaterEqual(v_lu, 1e-5)
            self.assertLessEqual(v_lu, 1e-2)
            self.assertAlmostEqual(lu.from_unit(lu.to_unit(v_lu)), v_lu, places=6)

            v_q = qlu.sample(rng)
            self.assertEqual(v_q % 4, 0)
            self.assertIn(ch.sample(rng), ch.options)

    def test_tpe_outperforms_random_on_synthetic_surface(self) -> None:
        space = SearchSpace(
            {
                "lr": LogUniform(1e-5, 1e-2),
                "rank": Choice((4, 8, 16, 32, 64)),
                "dropout": Uniform(0.0, 0.3),
            }
        )

        def eval_fn(cfg: dict) -> float:
            lr_err = (math.log10(cfg["lr"]) - math.log10(2.0e-4)) ** 2
            rank_err = ((math.log2(cfg["rank"]) - 4.0) / 2.0) ** 2
            drop_err = (cfg["dropout"] - 0.05) ** 2 * 4.0
            return 1.1 + lr_err + 0.3 * rank_err + drop_err

        tpe = TPESampler(space, mode="min", n_startup_trials=8, n_ei_candidates=64)
        rnd = RandomSampler(space)
        rng_tpe = np.random.default_rng(42)
        rng_rnd = np.random.default_rng(42)

        tpe_vals: list[float] = []
        rnd_vals: list[float] = []
        for step in range(36):
            c_t = tpe.suggest(rng_tpe)
            v_t = eval_fn(c_t)
            tpe.observe(TrialObservation(config=c_t, metric=v_t, step=step + 1))
            tpe_vals.append(v_t)

            c_r = rnd.suggest(rng_rnd)
            v_r = eval_fn(c_r)
            rnd.observe(TrialObservation(config=c_r, metric=v_r, step=step + 1))
            rnd_vals.append(v_r)

        self.assertLess(min(tpe_vals), 1.20)
        self.assertLess(min(tpe_vals), min(rnd_vals))
        self.assertLess(float(np.mean(sorted(tpe_vals)[:5])), float(np.mean(sorted(rnd_vals)[:5])))

    def test_pareto_frontier_dominance(self) -> None:
        pts = [
            ParetoPoint("t0", val_loss=1.20, peak_vram_gb=48.0, step_wall_ms=30.0, config={}),
            ParetoPoint("t1", val_loss=1.25, peak_vram_gb=50.0, step_wall_ms=35.0, config={}),  # dominated by t0
            ParetoPoint("t2", val_loss=1.24, peak_vram_gb=22.0, step_wall_ms=32.0, config={}),  # better VRAM
            ParetoPoint("t3", val_loss=1.28, peak_vram_gb=24.0, step_wall_ms=18.0, config={}),  # better latency
        ]
        frontier = ParetoFrontier.extract(pts)
        ids = [p.trial_id for p in frontier]
        self.assertEqual(ids, ["t0", "t2", "t3"])


class TestASHASchedulerAndCluster(unittest.TestCase):
    def test_asha_rung_milestones_and_straggler_non_blocking(self) -> None:
        sched = ASHAScheduler(metric="val_loss", mode="min", max_t=27, grace_period=1, reduction_factor=3)
        self.assertEqual([r.milestone for r in sched.brackets[0]], [1, 3, 9, 27])

        # Trial 0 starts but acts as a straggler (never reports rung 1).
        t0 = Trial(trial_id="t0", config={}, lora_config=LoRAConfig())
        t1 = Trial(trial_id="t1", config={}, lora_config=LoRAConfig())
        t2 = Trial(trial_id="t2", config={}, lora_config=LoRAConfig())
        t3 = Trial(trial_id="t3", config={}, lora_config=LoRAConfig())
        for t in (t0, t1, t2, t3):
            sched.on_trial_add(t)

        d1 = sched.on_trial_result(t1, {"training_iteration": 1, "val_loss": 1.80})
        d2 = sched.on_trial_result(t2, {"training_iteration": 1, "val_loss": 1.60})
        d3 = sched.on_trial_result(t3, {"training_iteration": 1, "val_loss": 1.25})

        self.assertEqual(d1, ASHAScheduler.PAUSE)
        self.assertEqual(d2, ASHAScheduler.PAUSE)
        # t3 completes 3rd at rung 1 with the best metric and promotes immediately despite t0 straggling.
        self.assertEqual(d3, ASHAScheduler.CONTINUE)
        self.assertLessEqual(len(sched.brackets[0][0].promoted), 1)

    def test_cluster_placement_group_nvlink_preference(self) -> None:
        cluster = ClusterResourceManager()
        self.assertEqual(cluster.total_gpus, 8)
        pg1 = cluster.allocate(world_size=2, required_vram_gb=18.0)
        self.assertIsNotNone(pg1)
        assert pg1 is not None
        self.assertEqual(pg1.interconnect, "NVLink")
        self.assertEqual(pg1.gpu_indices, (0, 1))
        self.assertEqual(cluster.available_gpus(), 6)

        pg2 = cluster.allocate(world_size=4, required_vram_gb=18.0)
        self.assertIsNotNone(pg2)
        assert pg2 is not None
        # Since node-a100-0 only has 2 GPUs left, 4-GPU gang scheduling routes to node-l4-1.
        self.assertEqual(pg2.node_id, "node-l4-1")
        self.assertEqual(cluster.available_gpus(), 2)

        cluster.release(pg1.pg_id)
        cluster.release(pg2.pg_id)
        self.assertEqual(cluster.available_gpus(), 8)

    def test_replay_arena_asha_beats_fifo_and_catches_oom(self) -> None:
        trace_path = Path(__file__).resolve().parent.parent / "data" / "lora_benchmark_traces.json"
        payload = json.loads(trace_path.read_text(encoding="utf-8"))
        traces = payload["traces"]
        self.assertGreaterEqual(len(traces), 48)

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
            for tr in traces[:36]
        ]

        # Oracle among VRAM-feasible configurations
        feasible_losses = [
            float(tr["rung_val_loss"]["27"])
            for tr in traces[:36]
            if float(tr["peak_vram_gb"]) + 0.5 <= 80.0
        ]
        oracle_best = min(feasible_losses)

        cluster = ClusterResourceManager()
        asha_arena = DistributedTuneArena(
            cluster=cluster,
            scheduler=ASHAScheduler(max_t=27, grace_period=1, reduction_factor=3),
            backend="replay",
            seed=42,
        )
        asha_res = asha_arena.run(fixed_configs=fixed_configs, max_t=27)

        fifo_arena = DistributedTuneArena(
            cluster=ClusterResourceManager(),
            scheduler=FIFOScheduler(max_t=27),
            backend="replay",
            seed=42,
        )
        fifo_res = fifo_arena.run(fixed_configs=fixed_configs, max_t=27)

        self.assertEqual(cluster.available_gpus(), cluster.total_gpus)
        self.assertGreater(asha_res.oom_rejected_count, 0)
        self.assertGreaterEqual(asha_res.compute_speedup_vs_fifo, 1.8)
        self.assertLess(asha_res.total_gpu_steps, fifo_res.total_gpu_steps)
        self.assertLessEqual(asha_res.best_trial.best_metric - oracle_best, 0.05)

        # Verify asynchronous ASHA promotions obey theoretical n/eta + O(log n) upper bound
        for r_info in asha_res.scheduler_summary["brackets"][0]:
            if r_info["recorded"] >= 3 and r_info["milestone"] < 27:
                bound = math.ceil(r_info["recorded"] / 3.0) + math.ceil(math.log2(r_info["recorded"]))
                self.assertLessEqual(r_info["promoted"], bound)

    def test_live_pytorch_distributed_arena_end_to_end(self) -> None:
        cluster = ClusterResourceManager(
            [
                GPUNodeSpec(
                    node_id="local-sim-node",
                    gpu_type="A100-80GB",
                    num_gpus=4,
                    vram_per_gpu_gb=80.0,
                )
            ]
        )
        space = SearchSpace(
            {
                "rank": Choice((4, 8, 16)),
                "alpha_ratio": Choice((1.0, 2.0)),
                "lr": LogUniform(5e-4, 5e-3),
                "dropout": Choice((0.0, 0.05)),
                "weight_decay": Choice((0.01,)),
                "target_modules": Choice(("q_v", "q_k_v_o", "q_k_v_o_mlp")),
                "use_rslora": Choice((False, True)),
                "micro_batch_size": Choice((8,)),
            }
        )
        arena = DistributedTuneArena(
            search_space=space,
            cluster=cluster,
            scheduler=ASHAScheduler(max_t=9, grace_period=1, reduction_factor=3),
            sampler=TPESampler(space, mode="min", n_startup_trials=4, n_ei_candidates=24),
            backend="pytorch",
            model_profile="mini-64m",
            max_workers=4,
            seed=17,
        )
        res = arena.run(num_samples=9, max_t=9)
        self.assertEqual(len(res.trials), 9)
        self.assertGreater(res.compute_speedup_vs_fifo, 1.3)
        self.assertEqual(res.best_trial.current_step, 9)
        self.assertGreaterEqual(len(res.pareto_frontier), 1)
        self.assertEqual(cluster.available_gpus(), 4)
        self.assertNotIn(
            TrialStatus.PAUSED,
            [t.status for t in res.trials],
        )


class TestFastAPIControlPlane(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_health_and_topology(self) -> None:
        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

        r_topo = self.client.get("/api/v1/cluster/topology")
        self.assertEqual(r_topo.status_code, 200)
        topo = r_topo.json()
        self.assertEqual(topo["total_gpus"], 8)
        self.assertEqual(len(topo["nodes"]), 2)

    def test_memory_estimator_endpoint(self) -> None:
        r = self.client.post(
            "/api/v1/lora/estimate-memory",
            json={
                "rank": 16,
                "alpha": 32.0,
                "target_modules": "q_k_v_o_mlp",
                "micro_batch_size": 4,
                "world_size": 2,
                "model_profile": "llama3-8b",
            },
        )
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertTrue(data["fits_a100_80gb"])
        self.assertFalse(data["fits_l4_24gb"])
        self.assertGreater(data["ring_allreduce_ms"], 0.0)

    def test_replay_benchmark_and_experiment_latency(self) -> None:
        t0 = time.perf_counter()
        r_bench = self.client.post(
            "/api/v1/replay-benchmark",
            json={"max_trials": 36, "reduction_factor": 3, "grace_period": 1, "max_t": 27},
        )
        elapsed = time.perf_counter() - t0
        self.assertEqual(r_bench.status_code, 200)
        self.assertLess(elapsed, 5.0)

        bench = r_bench.json()
        asha = bench["schedulers"]["asha"]
        self.assertGreaterEqual(asha["compute_speedup_vs_fifo"], 1.8)
        self.assertLessEqual(asha["regret_vs_oracle"], 0.05)

        r_exp = self.client.post(
            "/api/v1/experiments",
            json={"num_samples": 18, "max_t": 27, "backend": "replay", "sampler": "tpe"},
        )
        self.assertEqual(r_exp.status_code, 200)
        exp = r_exp.json()
        self.assertEqual(exp["scheduler"], "ASHAScheduler")
        self.assertGreater(len(exp["pareto_frontier"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
