#!/usr/bin/env python3
"""
Run Hybrid BO+MCTS sweep for Kimi Linear hybrid architecture search.
Combines MCTS for KDA ratio selection with BO for continuous hyperparameter optimization.
"""

import os
import argparse

from experiments.attn_tinyshakespeare.kimi_hybrid_sweep import run_hybrid_sweep


def main():
    parser = argparse.ArgumentParser(description="Kimi Linear Hybrid BO+MCTS Sweep")
    parser.add_argument("--out", type=str, default="/Users/robbiepasquale/dev/exp/experiments/attn_tinyshakespeare/run",
                       help="Output directory")
    parser.add_argument("--wandb_project", type=str, default="kimi-hybrid-sweep",
                       help="WandB project name")
    parser.add_argument("--n_iterations", type=int, default=50,
                       help="Number of hybrid search iterations")
    parser.add_argument("--kda_ratios", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6],
                       help="KDA:MLA ratios to explore")
    parser.add_argument("--bo_init_per_ratio", type=int, default=3,
                       help="Initial BO trials per KDA ratio")
    parser.add_argument("--max_steps", type=int, default=10000,
                       help="Maximum training steps per trial")
    parser.add_argument("--eval_interval", type=int, default=100,
                       help="Evaluation interval")
    parser.add_argument("--early_stopping_patience", type=int, default=50,
                       help="Early stopping patience")
    parser.add_argument("--grpo_weight", type=float, default=0.3,
                       help="GRPO loss weight")
    parser.add_argument("--grpo_interval", type=int, default=30,
                       help="GRPO update interval")
    parser.add_argument("--grpo_metrics", type=str, nargs="+",
                       default=["perplexity", "diversity", "length"],
                       help="GRPO metrics")
    parser.add_argument("--use_subword", action="store_true",
                       help="Use subword tokenization instead of character-level")
    parser.add_argument("--subword_model", type=str, default="gpt2",
                       choices=["gpt2", "cl100k_base", "p50k_base"],
                       help="Subword tokenizer model")
    
    args = parser.parse_args()
    
    print(f"\n{'='*60}")
    print(f"Kimi Linear Hybrid BO+MCTS Sweep")
    print(f"Output: {args.out}")
    print(f"WandB Project: {args.wandb_project}")
    print(f"Iterations: {args.n_iterations}")
    print(f"KDA:MLA ratios: {args.kda_ratios}")
    print(f"BO init per ratio: {args.bo_init_per_ratio}")
    print(f"Tokenization: {'Subword (' + args.subword_model + ')' if args.use_subword else 'Character-level'}")
    print(f"{'='*60}\n")
    
    os.makedirs(args.out, exist_ok=True)
    
    best_config, best_loss = run_hybrid_sweep(
        output_dir=args.out,
        base_config=None,
        n_iterations=args.n_iterations,
        kda_ratio_options=tuple(args.kda_ratios),
        bo_init_per_ratio=args.bo_init_per_ratio,
        max_steps=args.max_steps,
        eval_interval=args.eval_interval,
        use_grpo=True,
        grpo_weight=args.grpo_weight,
        grpo_interval=args.grpo_interval,
        grpo_metrics=args.grpo_metrics,
        early_stopping_patience=args.early_stopping_patience,
        wandb_project=args.wandb_project,
        use_subword_tokenization=args.use_subword,
        subword_model=args.subword_model,
    )
    
    print(f"\n{'='*60}")
    print(f"Hybrid Sweep complete!")
    print(f"Best validation loss: {best_loss:.4f}")
    print(f"Best configuration:")
    for k, v in best_config.items():
        print(f"  {k}: {v}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

