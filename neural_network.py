import os
import argparse

from experiments.attn_tinyshakespeare.train import train_run, get_device
from experiments.attn_tinyshakespeare.sweep import run_sweep
from experiments.attn_tinyshakespeare.viz import plot_training_log
from experiments.attn_tinyshakespeare.mixture_training import (
    create_mixture_trainer, train_with_mixture, MixtureConfig, ExpertConfig
)


def main():
    parser = argparse.ArgumentParser(description="Train Transformer on Tiny Shakespeare with Muon optimizer")
    parser.add_argument("--out", type=str, default="experiments/attn_tinyshakespeare/run")
    parser.add_argument("--block_size", type=int, default=256)
    parser.add_argument("--embed_dim", type=int, default=256)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max_steps", type=int, default=1000,
                       help="Maximum training steps (use large number like 50000 for convergence)")
    parser.add_argument("--eval_interval", type=int, default=100,
                       help="Evaluate every N steps")
    parser.add_argument("--early_stopping_patience", type=int, default=None,
                       help="Early stopping patience (evaluations without improvement, None = disabled)")
    parser.add_argument("--sweep", action="store_true", help="Run Bayesian sweep over lr and dropout")
    parser.add_argument("--use_grpo", action="store_true", help="Enable GRPO training with candidate generation")
    parser.add_argument("--grpo_weight", type=float, default=0.3, help="Weight for GRPO loss (0.0-1.0)")
    parser.add_argument("--grpo_interval", type=int, default=5, help="Do GRPO update every N steps")
    parser.add_argument("--grpo_M", type=int, default=4, help="Number of candidate generations per input")
    parser.add_argument("--grpo_beta_kl", type=float, default=0.05, help="KL penalty weight to reference policy")
    parser.add_argument("--use_mixture", action="store_true", help="Enable mixture of GRPO experts")
    parser.add_argument("--mixture_experts", type=str, nargs="+", 
                       default=["bleu", "rouge", "perplexity"],
                       help="List of expert metric types (bleu, rouge, perplexity, length, diversity)")
    parser.add_argument("--routing_method", type=str, default="distribution_match",
                       choices=["distribution_match", "learned", "uniform", "weighted"],
                       help="Routing method for mixture of experts")
    parser.add_argument("--use_kimi_linear", action="store_true",
                       help="Use Kimi Linear architecture (KDA attention)")
    parser.add_argument("--kda_ratio", type=int, default=3,
                       help="KDA:MLA ratio (default 3:1, meaning 3 KDA layers per 1 full attention layer)")
    parser.add_argument("--grpo_metrics", type=str, nargs="+",
                       help="List of GRPO metrics to use (e.g., perplexity diversity length)")
    parser.add_argument("--grpo_generation_length", type=int, default=None,
                       help="Maximum generation length for GRPO (default: same as block_size)")
    parser.add_argument("--use_subword", action="store_true",
                       help="Use subword tokenization (BPE) instead of character-level")
    parser.add_argument("--subword_model", type=str, default="gpt2",
                       choices=["gpt2", "cl100k_base", "p50k_base"],
                       help="Subword tokenizer model (gpt2=50k vocab, cl100k_base=100k vocab)")
    parser.add_argument("--use_generative_judge", action="store_true",
                       help="Enable generative judge-critic system with iterative feedback")
    parser.add_argument("--critic_principles", type=str, nargs="+",
                       default=["coherence", "creativity", "structure", "relevance", "quality"],
                       help="Principles for critic evaluation")
    parser.add_argument("--generative_judge_weight", type=float, default=0.3,
                       help="Weight for critic-based GRPO loss (0.0-1.0)")
    args = parser.parse_args()

    print(f"\n{'#'*60}")
    print(f"# Tiny Shakespeare Transformer Training")
    print(f"# Output directory: {args.out}")
    print(f"{'#'*60}\n")

    os.makedirs(args.out, exist_ok=True)

    if args.sweep:
        print("[Main] Running Bayesian Optimization sweep mode\n")
        base_cfg = {
            "block_size": args.block_size,
            "embed_dim": args.embed_dim,
            "depth": args.depth,
            "num_heads": args.heads,
            "batch_size": args.batch_size,
            "max_steps": args.max_steps,
            "eval_interval": args.eval_interval,
        }
        best_params, best_obj = run_sweep(args.out, base_cfg, n_init=4, n_iter=6)
        print(f"\n[Main] Sweep complete. Best params: {best_params}")
        print(f"[Main] Best validation loss: {best_obj:.4f}")
        print(f"[Main] Running final training with best parameters...\n")
        result = train_run(args.out, block_size=args.block_size, embed_dim=args.embed_dim, depth=args.depth,
                           num_heads=args.heads, dropout=best_params["dropout"], lr=best_params["lr"],
                           batch_size=args.batch_size, max_steps=args.max_steps, eval_interval=args.eval_interval,
                           early_stopping_patience=args.early_stopping_patience,
                           use_grpo=args.use_grpo, grpo_weight=args.grpo_weight, grpo_interval=args.grpo_interval,
                           grpo_group_M=args.grpo_M, grpo_beta_kl=args.grpo_beta_kl,
                           grpo_metrics=args.grpo_metrics, grpo_generation_length=args.grpo_generation_length,
                           use_kimi_linear=args.use_kimi_linear, kda_ratio=args.kda_ratio,
                           use_subword_tokenization=args.use_subword, subword_model=args.subword_model,
                           use_generative_judge=args.use_generative_judge, critic_principles=args.critic_principles,
                           generative_judge_weight=args.generative_judge_weight)
    else:
        print("[Main] Running single training run\n")
        result = train_run(args.out, block_size=args.block_size, embed_dim=args.embed_dim, depth=args.depth,
                           num_heads=args.heads, dropout=args.dropout, lr=args.lr, batch_size=args.batch_size,
                           max_steps=args.max_steps, eval_interval=args.eval_interval,
                           early_stopping_patience=args.early_stopping_patience,
                           use_grpo=args.use_grpo, grpo_weight=args.grpo_weight, grpo_interval=args.grpo_interval,
                           grpo_group_M=args.grpo_M, grpo_beta_kl=args.grpo_beta_kl,
                           grpo_metrics=args.grpo_metrics, grpo_generation_length=args.grpo_generation_length,
                           use_kimi_linear=args.use_kimi_linear, kda_ratio=args.kda_ratio,
                           use_subword_tokenization=args.use_subword, subword_model=args.subword_model,
                           use_generative_judge=args.use_generative_judge, critic_principles=args.critic_principles,
                           generative_judge_weight=args.generative_judge_weight)

    log = result.get("log", [])
    plot_path = os.path.join(args.out, "plots", "loss.png")
    plot_training_log(log, plot_path)
    print(f"\n[Main] Final results:")
    print(f"  Best validation loss: {result.get('best_val'):.4f}")
    print(f"  Training steps completed: {result.get('final_step')}")
    if log:
        print(f"  Evaluations logged: {len(log)}")
    if os.path.exists(plot_path):
        print(f"  Loss plot saved to: {plot_path}")
    print()


if __name__ == "__main__":
    main()


