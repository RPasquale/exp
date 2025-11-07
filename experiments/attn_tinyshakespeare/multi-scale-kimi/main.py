#!/usr/bin/env python3
"""
Main Entry Point for Multi-Scale Kimi Training

This is the complete, isolated implementation of the BEST AND ALL ENHANCED FEATURES MODEL:
- Multi-tokenization (character + subword + word)
- Multi-token prediction (permanent)
- Enhanced KDA with all improvements
- Enhanced MLA with RoPE and sparse attention
- GRPO training support
"""

import argparse
import os
import sys

# Add current directory to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from train import train_run, get_device
from hybrid_sweep import run_hybrid_sweep


def main():
    parser = argparse.ArgumentParser(
        description="Train Multi-Scale Kimi: Complete isolated implementation with ALL enhanced features"
    )
    
    # Output
    parser.add_argument("--out", type=str, default="./output",
                       help="Output directory for checkpoints and logs")
    
    # Model architecture
    parser.add_argument("--block_size", type=int, default=128,
                       help="Context window (default: 128 for memory efficiency)")
    parser.add_argument("--embed_dim", type=int, default=128,
                       help="Embedding dim (default: 128 for memory efficiency)")
    parser.add_argument("--depth", type=int, default=4,
                       help="Number of layers (default: 4 for memory efficiency)")
    parser.add_argument("--heads", type=int, default=4,
                       help="Number of heads (default: 4 for memory efficiency)")
    parser.add_argument("--dropout", type=float, default=0.1)
    
    # Training
    parser.add_argument("--batch_size", type=int, default=16,
                       help="Batch size (default: 16 for memory efficiency)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max_steps", type=int, default=1000,
                       help="Maximum training steps")
    parser.add_argument("--eval_interval", type=int, default=100,
                       help="Evaluate every N steps")
    parser.add_argument("--early_stopping_patience", type=int, default=None,
                       help="Early stopping patience (evaluations without improvement)")
    
    # KDA/MLA options
    parser.add_argument("--kda_ratio", type=int, default=3,
                       help="KDA:MLA ratio (default 3:1)")
    parser.add_argument("--kda_num_scales", type=int, default=1,
                       help="Number of multi-scale state matrices (default: 1)")
    parser.add_argument("--kda_use_learned_init", action="store_false", default=True,
                       help="Disable learned state initialization")
    parser.add_argument("--kda_use_residual", action="store_false", default=True,
                       help="Disable residual state updates")
    parser.add_argument("--kda_use_adaptive_gates", action="store_false", default=False,
                       help="Enable adaptive context-aware gates (default: False for memory)")
    parser.add_argument("--mla_use_rope", action="store_true", default=True,
                       help="Use RoPE in MLA layers")
    parser.add_argument("--mla_sparse_pattern", type=str, default="local_global",
                       choices=["local_global", "dilated", "block_sparse", "none"],
                       help="Sparse attention pattern for MLA")
    parser.add_argument("--mla_local_window", type=int, default=64,
                       help="Local attention window size")
    parser.add_argument("--mla_global_stride", type=int, default=8,
                       help="Global attention stride")
    
    # Multi-tokenization options
    parser.add_argument("--use_char_level", action="store_false", default=True,
                       help="Disable character-level tokenization")
    parser.add_argument("--use_subword_level", action="store_false", default=True,
                       help="Disable subword-level tokenization")
    parser.add_argument("--use_word_level", action="store_false", default=True,
                       help="Disable word-level tokenization")
    parser.add_argument("--subword_model", type=str, default="gpt2",
                       choices=["gpt2", "cl100k_base", "p50k_base"],
                       help="tiktoken model for subword tokenization")
    
    # Multi-token prediction (always enabled, but can customize steps)
    parser.add_argument("--multi_token_steps", type=int, nargs="+", default=[1, 2, 4, 8],
                       help="Multi-token prediction steps (default: [1, 2, 4, 8])")
    
    # GRPO options
    parser.add_argument("--use_grpo", action="store_true",
                       help="Enable GRPO training")
    parser.add_argument("--grpo_weight", type=float, default=0.3,
                       help="Weight for GRPO loss (0.0-1.0)")
    parser.add_argument("--grpo_interval", type=int, default=5,
                       help="Do GRPO update every N steps")
    parser.add_argument("--grpo_M", type=int, default=4,
                       help="Number of candidate generations per input")
    parser.add_argument("--grpo_beta_kl", type=float, default=0.05,
                       help="KL penalty weight to reference policy")
    parser.add_argument("--grpo_generation_length", type=int, default=None,
                       help="GRPO generation length (defaults to input length)")
    parser.add_argument("--grpo_metrics", type=str, nargs="+",
                       default=None,
                       choices=["logprob", "bleu", "rouge", "perplexity", "length", "diversity", "distinct"],
                       help="GRPO reward metrics")
    
    # WandB options
    parser.add_argument("--wandb_project", type=str, default=None,
                       help="WandB project name")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                       help="WandB run name")
    parser.add_argument("--wandb_log_interval", type=int, default=5,
                       help="Log to WandB every N steps (default: 5 for live updates)")
    
    # Sweep options
    parser.add_argument("--sweep", action="store_true",
                       help="Run hybrid BO+MCTS sweep instead of single training run")
    parser.add_argument("--sweep_iterations", type=int, default=50,
                       help="Number of sweep iterations")
    parser.add_argument("--sweep_init_per_ratio", type=int, default=3,
                       help="Initial BO trials per KDA ratio")
    parser.add_argument("--kda_ratio_options", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6],
                       help="KDA:MLA ratios to explore in sweep")
    
    args = parser.parse_args()
    
    # Run sweep or single training
    if args.sweep:
        print(f"\n[Main] Running Hybrid BO+MCTS Sweep")
        print(f"[Main] Iterations: {args.sweep_iterations}")
        print(f"[Main] KDA ratio options: {args.kda_ratio_options}")
        print(f"[Main] BO init per ratio: {args.sweep_init_per_ratio}\n")
        
        best_config, best_loss = run_hybrid_sweep(
            output_dir=args.out,
            base_config={
                "embed_dim": args.embed_dim,
                "depth": args.depth,
                "num_heads": args.heads,
                "batch_size": args.batch_size,
                "block_size": args.block_size,
                "lr": args.lr,
                "dropout": args.dropout,
            },
            n_iterations=args.sweep_iterations,
            kda_ratio_options=tuple(args.kda_ratio_options),
            bo_init_per_ratio=args.sweep_init_per_ratio,
            max_steps=args.max_steps,
            eval_interval=args.eval_interval,
            use_grpo=args.use_grpo,
            grpo_weight=args.grpo_weight,
            grpo_interval=args.grpo_interval,
            grpo_metrics=args.grpo_metrics,
            early_stopping_patience=args.early_stopping_patience,
            wandb_project=args.wandb_project or "multi-scale-kimi-hybrid-sweep",
        )
        
        print(f"\n[Main] Sweep completed!")
        print(f"[Main] Best validation loss: {best_loss:.4f}")
        print(f"[Main] Best configuration:")
        for k, v in best_config.items():
            print(f"  {k}: {v}")
        
        return {"best_config": best_config, "best_loss": best_loss}
    
    # Run single training
    stats = train_run(
        output_dir=args.out,
        block_size=args.block_size,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.heads,
        dropout=args.dropout,
        batch_size=args.batch_size,
        lr=args.lr,
        max_steps=args.max_steps,
        eval_interval=args.eval_interval,
        early_stopping_patience=args.early_stopping_patience,
        use_grpo=args.use_grpo,
        grpo_weight=args.grpo_weight,
        grpo_interval=args.grpo_interval,
        grpo_group_M=args.grpo_M,
        grpo_beta_kl=args.grpo_beta_kl,
        grpo_generation_length=args.grpo_generation_length,
        grpo_metrics=args.grpo_metrics,
        multi_token_steps=args.multi_token_steps,
        kda_ratio=args.kda_ratio,
        kda_num_scales=args.kda_num_scales,
        kda_use_learned_init=args.kda_use_learned_init,
        kda_use_residual=args.kda_use_residual,
        kda_use_adaptive_gates=args.kda_use_adaptive_gates,
        mla_use_rope=args.mla_use_rope,
        mla_sparse_pattern=args.mla_sparse_pattern if args.mla_sparse_pattern != "none" else None,
        mla_local_window=args.mla_local_window,
        mla_global_stride=args.mla_global_stride,
        use_char_level=args.use_char_level,
        use_subword_level=args.use_subword_level,
        use_word_level=args.use_word_level,
        subword_model=args.subword_model,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        wandb_log_interval=args.wandb_log_interval,
    )
    
    print(f"\n[Main] Training completed!")
    print(f"[Main] Best validation loss: {stats['best_val']:.4f}")
    print(f"[Main] Final step: {stats['final_step']}")
    
    return stats


if __name__ == "__main__":
    main()

