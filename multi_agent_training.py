# multi_agent_training.py
# Multi-agent orchestration between the graph world model and the K-Small policy agent.
# Coordinates alternating training, dataset augmentation, and shared hint generation.

import argparse
import os
import random
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from graph_world_model import (
    Config as WorldConfig,
    DatasetManager,
    GraphTrainer,
    RuntimeConfig,
    WorldModelSystem,
    Agent as WorldAgent,
    tok_hash_ids,
)
from graph_world_model import download_gnn_preset  # re-use helper
from k_small import (
    ByteTokenizer,
    CodeFeedbackAdapter,
    GRPOConfig,
    K2Config,
    K2Mini,
    RFTConfig,
    grpo_loop,
    rft_loop,
)


@dataclass
class WorldModelTrainConfig:
    env: str = "deepcoder"
    use_gnn: bool = True
    gnn_download: Optional[str] = "deepcoder"
    gnn_outdir: str = "datasets/deepcoder"
    gnn_arch: str = "gtr"
    gnn_steps: int = 200
    gnn_max_nodes: int = 8000
    updates: int = 300
    rollout_len: int = 128
    imagine_horizon: int = 30
    imagine_batch: int = 64
    log_interval: int = 50
    gnn_refresh_interval: int = 0
    align_weight: float = 0.05
    link_weight: float = 0.0
    model_scale: float = 1.0
    world_width: float = 1.0
    gnn_width: float = 1.0
    precision: str = "fp32"
    device: Optional[str] = None


@dataclass
class PolicyTrainConfig:
    rft_steps: int = 300
    grpo_steps: int = 150
    rft_lr: float = 5e-5
    grpo_lr: float = 1e-4
    temperature: float = 0.7
    top_p: float = 0.9
    kl_beta: float = 0.02
    max_prompt: int = 768
    max_target: int = 512
    samples_per_prompt: int = 4
    ema_decay: float = 0.995
    log_root: str = "multi_agent_runs"


class AugmentedAdapter:
    """Wrapper that mimics CodeFeedbackAdapter interface with augmented prompts."""

    def __init__(self, records: List[Dict[str, Any]]):
        self.records = records

    def sample(self) -> Optional[Dict[str, Any]]:
        if not self.records:
            return None
        return random.choice(self.records)

    def __len__(self):
        return len(self.records)


class HintGenerator:
    """Generates text hints for policy prompts using world-model outputs and graph similarity."""

    def __init__(
        self,
        world_system: WorldModelSystem,
        nodes_csv: Path,
        top_k: int = 3,
        device: Optional[torch.device] = None,
    ):
        self.world_system = world_system
        self.device = device or world_system.device
        self.top_k = top_k
        if not nodes_csv.exists():
            raise FileNotFoundError(f"Expected nodes.csv at {nodes_csv}")
        self.nodes_df = pd.read_csv(nodes_csv)
        self._precompute_similarity_vectors()

    def _precompute_similarity_vectors(self):
        texts = self.nodes_df["text"].fillna("").astype(str).tolist()
        self.node_vectors = np.stack([self._bag_of_words_hash(t) for t in texts], axis=0)
        norms = np.linalg.norm(self.node_vectors, axis=1, keepdims=True) + 1e-8
        self.node_vectors = self.node_vectors / norms

    @staticmethod
    def _bag_of_words_hash(text: str, dim: int = 4096) -> np.ndarray:
        vec = np.zeros(dim, dtype=np.float32)
        for token in text.lower().split():
            idx = hash(token) % dim
            vec[idx] += 1.0
        norm = np.linalg.norm(vec) + 1e-8
        return vec / norm

    def planner_value(self, prompt: str) -> float:
        cfg = self.world_system.cfg
        device = self.device
        token_ids = tok_hash_ids(prompt, cfg.vocab_size, cfg.max_len)
        tokens = torch.tensor(token_ids, device=device).unsqueeze(0)
        enc_out = self.world_system.agent.encoder(tokens, sample=False)
        z = enc_out.latent
        context = torch.zeros((1, cfg.z_dim), device=device)
        return self.world_system.planner.tree_search(z, context)

    def nearest_neighbors(self, prompt: str) -> List[Tuple[int, float]]:
        vec = self._bag_of_words_hash(prompt)
        sim = self.node_vectors @ vec
        idx = np.argsort(-sim)[: self.top_k]
        return [(int(i), float(sim[i])) for i in idx]

    def build_hint(self, prompt: str) -> str:
        plan_value = self.planner_value(prompt)
        neighbors = self.nearest_neighbors(prompt)
        lines = [
            f"Predicted latent reward: {plan_value:.3f}",
            "Closest graph tasks:",
        ]
        for rank, (idx, score) in enumerate(neighbors, start=1):
            row = self.nodes_df.iloc[idx]
            text_snip = (row.get("text") or "").strip().replace("\n", " ")
            text_snip = text_snip[:160] + ("..." if len(text_snip) > 160 else "")
            sol_snip = (row.get("solution") or "").strip().replace("\n", " ")
            sol_snip = sol_snip[:160] + ("..." if len(sol_snip) > 160 else "")
            lines.append(
                f"{rank}. sim={score:.3f} | task: {text_snip} | reference: {sol_snip}"
            )
        return "\n".join(lines)


class GraphWorldGRM:
    """Generative reward model view built from the world model and graph hints."""

    def __init__(self, world_system: WorldModelSystem, hint_generator: HintGenerator):
        self.world_system = world_system
        self.hint_generator = hint_generator
        self.device = world_system.device
        self.cfg = world_system.cfg
        self.agent = world_system.agent
        self.agent.eval()

    def _encode_text(self, text: str) -> torch.Tensor:
        ids = tok_hash_ids(text, self.cfg.vocab_size, self.cfg.max_len)
        tokens = torch.tensor(ids, device=self.device).unsqueeze(0)
        with torch.no_grad():
            enc_out = self.agent.encoder(tokens, sample=False)
        return enc_out.latent.squeeze(0)

    def _score_candidates(self, prompt: str, candidates: List[str], gold_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if not candidates:
            return torch.zeros(0), torch.zeros(0)
        latent_list = []
        base_prompt = prompt.strip()
        for code in candidates:
            combined = f"{base_prompt}\n{code}"
            latent_list.append(self._encode_text(combined))
        latents = torch.stack(latent_list, dim=0)
        gold_idx = max(0, min(gold_idx, latents.size(0) - 1))
        gold = latents[gold_idx]
        sims = F.cosine_similarity(latents, gold.unsqueeze(0), dim=-1)
        scores = torch.clamp((sims + 1.0) * 5.0, 0.0, 10.0)
        return scores, sims

    def transform_record(self, record: Dict[str, Any], iteration: int) -> Dict[str, Any]:
        prompt = record.get("task", "")
        candidates = record.get("candidates", [])
        codes = [c.get("code", "") for c in candidates]
        if not codes:
            return record

        gold_idx = int(record.get("best_index", 0)) if "best_index" in record else 0
        scores, sims = self._score_candidates(prompt, codes, gold_idx)
        if scores.numel() == 0:
            return record

        neighbors = self.hint_generator.nearest_neighbors(prompt)
        plan_value = self.hint_generator.planner_value(prompt)
        hint_text = self.hint_generator.build_hint(prompt)

        principles = [
            f"Maximize latent reward predicted at {plan_value:.2f}.",
        ]
        for idx, score in neighbors[:2]:
            row = self.hint_generator.nodes_df.iloc[idx]
            text_snip = (row.get("text") or "").strip().replace("\n", " ")
            text_snip = text_snip[:120] + ("..." if len(text_snip) > 120 else "")
            principles.append(f"Incorporate patterns similar to '{text_snip}' (sim {score:.2f}).")
        while len(principles) < 3:
            principles.append("Align solution structure with known passing implementations.")

        new_candidates = []
        for idx, (cand, score, sim) in enumerate(zip(candidates, scores, sims)):
            code = cand.get("code", "")
            if score >= 8.0:
                feedback = "Structure aligns with reference latent; mirrors known correct solution."
            elif score >= 5.0:
                feedback = "Partially consistent with known solutions; refine control flow and edge cases."
            else:
                feedback = "Diverges from trusted patterns; review algorithmic steps and constraints."
            new_candidates.append(
                {
                    "code": code,
                    "feedback": feedback,
                    "score": float(round(score.item(), 2)),
                    "is_correct": bool(score.item() >= 8.0),
                }
            )

        best_idx = int(torch.argmax(scores).item())
        augmented_task = f"{prompt}\n\n# Graph-World Hint (iter {iteration}):\n{hint_text}"
        return {
            "task": augmented_task,
            "candidates": new_candidates,
            "best_index": best_idx,
            "principles": principles,
        }


class MultiAgentOrchestrator:
    def __init__(
        self,
        world_cfg: WorldModelTrainConfig,
        policy_cfg: PolicyTrainConfig,
        iterations: int = 1,
        seed: int = 0,
    ):
        self.world_cfg = world_cfg
        self.policy_cfg = policy_cfg
        self.iterations = iterations
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        os.makedirs(policy_cfg.log_root, exist_ok=True)

    def _build_world_args(self) -> SimpleNamespace:
        return SimpleNamespace(
            env=self.world_cfg.env,
            use_gnn=self.world_cfg.use_gnn,
            gnn_data=None,
            gnn_download=self.world_cfg.gnn_download,
            gnn_outdir=self.world_cfg.gnn_outdir,
            gnn_steps=self.world_cfg.gnn_steps,
            gnn_max_nodes=self.world_cfg.gnn_max_nodes,
            gnn_node_path=None,
            gnn_graph_path=None,
            gnn_arch=self.world_cfg.gnn_arch if hasattr(self.world_cfg, "gnn_arch") else "gtr",
            align_weight=self.world_cfg.align_weight,
            link_weight=self.world_cfg.link_weight,
            gnn_refresh_interval=self.world_cfg.gnn_refresh_interval,
            log_interval=self.world_cfg.log_interval,
        )

    def train_world_model(self) -> Tuple[WorldModelSystem, GraphTrainer, DatasetManager]:
        runtime = RuntimeConfig(
            device_arg=self.world_cfg.device,
            precision=self.world_cfg.precision,
        )
        device = runtime.resolve_device()
        cfg = WorldConfig(
            model_scale=self.world_cfg.model_scale,
            world_width=self.world_cfg.world_width,
            gnn_width=self.world_cfg.gnn_width,
        )
        cfg.updates = self.world_cfg.updates
        cfg.rollout_len = self.world_cfg.rollout_len
        cfg.imagine_horizon = self.world_cfg.imagine_horizon
        cfg.imagine_batch = self.world_cfg.imagine_batch
        cfg.apply_scales()

        agent = WorldAgent(cfg).to(device)
        dataset_manager = DatasetManager(cfg, device)
        world_args = self._build_world_args()
        env, _ = dataset_manager.make_env(world_args, agent)

        graph_trainer = GraphTrainer(runtime, cfg, device)
        gnn_adapter, gnn_svc, _, _ = graph_trainer.setup_if_needed(world_args, agent)

        system = WorldModelSystem(cfg, runtime, device, agent, env, gnn_adapter, gnn_svc, graph_trainer, dataset_manager)
        system.train(world_args)
        return system, graph_trainer, dataset_manager

    def _augment_policy_dataset(
        self,
        world_grm,
        base_adapter: CodeFeedbackAdapter,
        iteration: int,
    ) -> AugmentedAdapter:
        augmented_records = []
        for rec in base_adapter.records:
            new_rec = world_grm.transform_record(rec, iteration)
            augmented_records.append(new_rec)
        return AugmentedAdapter(augmented_records)

    def train_policy(self, adapter: AugmentedAdapter, iteration: int):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = K2Config()
        model = K2Mini(cfg).to(device)
        for module in model.modules():
            if hasattr(module, "to") and module.__class__.__name__ == "RMSNorm":
                module.to(dtype=torch.float32)
        model.to(dtype=torch.float32)

        tok = ByteTokenizer(vocab_size=cfg.vocab_size)

        rft_cfg = RFTConfig(
            steps=self.policy_cfg.rft_steps,
            max_prompt_len=self.policy_cfg.max_prompt,
            max_target_len=self.policy_cfg.max_target,
            lr=self.policy_cfg.rft_lr,
        )
        print(f"[MultiAgent] Iter {iteration} – SPCT RFT")
        rft_loop(model, tok, adapter, str(device), rft_cfg)

        grpo_cfg = GRPOConfig(
            steps=self.policy_cfg.grpo_steps,
            samples_per_prompt=self.policy_cfg.samples_per_prompt,
            max_prompt_len=self.policy_cfg.max_prompt,
            max_target_len=self.policy_cfg.max_target,
            temperature=self.policy_cfg.temperature,
            top_p=self.policy_cfg.top_p,
            lr=self.policy_cfg.grpo_lr,
            kl_beta=self.policy_cfg.kl_beta,
            ema_decay=self.policy_cfg.ema_decay,
        )
        print(f"[MultiAgent] Iter {iteration} – SPCT GRPO")
        grpo_loop(model, tok, adapter, str(device), grpo_cfg)

        os.makedirs(self.policy_cfg.log_root, exist_ok=True)
        ckpt_path = Path(self.policy_cfg.log_root) / f"k_small_iter{iteration}.pt"
        torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, ckpt_path)
        print(f"[MultiAgent] Iter {iteration} – saved policy checkpoint to {ckpt_path}")

    def run(self):
        code_feedback_adapter = CodeFeedbackAdapter()
        for iteration in range(1, self.iterations + 1):
            print(f"\n[MultiAgent] ===== Iteration {iteration}/{self.iterations} =====")
            world_system, graph_trainer, _ = self.train_world_model()

            nodes_csv = Path(self.world_cfg.gnn_outdir) / "nodes.csv"
            if not nodes_csv.exists() and self.world_cfg.gnn_download:
                download_gnn_preset(self.world_cfg.gnn_download, self.world_cfg.gnn_outdir, max_rows=self.world_cfg.gnn_max_nodes)
            hint_generator = HintGenerator(world_system, nodes_csv, top_k=3, device=world_system.device)
            world_grm = GraphWorldGRM(world_system, hint_generator)
            augmented_adapter = self._augment_policy_dataset(world_grm, code_feedback_adapter, iteration)

            self.train_policy(augmented_adapter, iteration)


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-agent training orchestration for world model and K-Small agent.")
    parser.add_argument("--iterations", type=int, default=1, help="Number of world-model + policy training cycles.")
    parser.add_argument("--env", type=str, default="deepcoder", choices=["deepcoder", "synthetic2rl", "codecontests", "text"], help="World-model environment.")
    parser.add_argument("--gnn-download", type=str, default="deepcoder", choices=["deepcoder", "synthetic2rl", "codecontests"], help="Graph preset to download.")
    parser.add_argument("--gnn-outdir", type=str, default="datasets/deepcoder", help="Where to cache graph preset CSV.")
    parser.add_argument("--gnn-arch", type=str, default="gtr", choices=["gtr", "gatv2"], help="Graph encoder architecture.")
    parser.add_argument("--world-updates", type=int, default=300)
    parser.add_argument("--world-rollout", type=int, default=128)
    parser.add_argument("--world-precision", type=str, default="fp32", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--world-device", type=str, default=None, help="Force device for world model (cuda/mps/cpu).")
    parser.add_argument("--policy-rft-steps", type=int, default=300)
    parser.add_argument("--policy-grpo-steps", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    world_cfg = WorldModelTrainConfig(
        env=args.env,
        gnn_download=args.gnn_download,
        gnn_outdir=args.gnn_outdir,
        gnn_arch=args.gnn_arch,
        updates=args.world_updates,
        rollout_len=args.world_rollout,
        precision=args.world_precision,
        device=args.world_device,
    )
    policy_cfg = PolicyTrainConfig(
        rft_steps=args.policy_rft_steps,
        grpo_steps=args.policy_grpo_steps,
    )
    orchestrator = MultiAgentOrchestrator(world_cfg, policy_cfg, iterations=args.iterations, seed=args.seed)
    orchestrator.run()


if __name__ == "__main__":
    main()
