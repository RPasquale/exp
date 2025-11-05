#!/usr/bin/env python3
"""
Run Bayesian Optimization sweep for Kimi Linear architecture with WandB logging.
Conservative memory settings to prevent OOM.
"""

import os
import argparse

from experiments.attn_tinyshakespeare.kimi_sweep import run_kimi_sweep


def main():
    parser = argparse.ArgumentParser(description="Kimi Linear Bayesian Optimization Sweep")
    parser.add_argument("--out", type=str, default="/Users/robbiepasquale/dev/exp/experiments/attn_tinyshakespeare/run",
                       help="Output directory")
    parser.add_argument("--wandb_project", type=str, default="kimi-linear-sweep",
                       help="WandB project name")
    parser.add_argument("--n_init", type=int, default=8,
                       help="Number of random initialization trials")
    parser.add_argument("--n_iter", type=int, default=20,
                       help="Number of GP-guided iterations")
    parser.add_argument("--max_steps", type=int, default=10000,
                       help="Maximum training steps per trial")
    parser.add_argument("--eval_interval", type=int, default=100,
                       help="Evaluation interval")
    parser.add_argument("--early_stopping_patience", type=int, default=50,
                       help="Early stopping patience (evaluations)")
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
    print(f"Kimi Linear Bayesian Optimization Sweep")
    print(f"Output: {args.out}")
    print(f"WandB Project: {args.wandb_project}")
    print(f"Initial trials: {args.n_init}, GP iterations: {args.n_iter}")
    print(f"{'='*60}\n")
    
    os.makedirs(args.out, exist_ok=True)
    
    best_params, best_loss = run_kimi_sweep(
        output_dir=args.out,
        base_cfg=None,
        n_init=args.n_init,
        n_iter=args.n_iter,
        wandb_project=args.wandb_project,
        max_steps=args.max_steps,
        eval_interval=args.eval_interval,
        use_grpo=True,
        grpo_weight=args.grpo_weight,
        grpo_interval=args.grpo_interval,
        grpo_metrics=args.grpo_metrics,
        early_stopping_patience=args.early_stopping_patience,
        use_subword_tokenization=args.use_subword,
        subword_model=args.subword_model,
    )
    
    print(f"\n{'='*60}")
    print(f"Sweep complete!")
    print(f"Best validation loss: {best_loss:.4f}")
    print(f"Best hyperparameters:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

