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
    parser.add_argument("--out", type=str, default="/Users/robbiepasquale/dev/exp/experiments/attn_tinyshakespeare/run")
    parser.add_argument("--block_size", type=int, default=128, help="Context window (default: 128 for memory efficiency)")
    parser.add_argument("--embed_dim", type=int, default=128, help="Embedding dim (default: 128 for memory efficiency)")
    parser.add_argument("--depth", type=int, default=4, help="Number of layers (default: 4 for memory efficiency)")
    parser.add_argument("--heads", type=int, default=4, help="Number of heads (default: 4 for memory efficiency)")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (default: 16 for memory efficiency)")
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
    parser.add_argument("--use_enhanced_kimi", action="store_true",
                        help="Use enhanced KDA with all improvements")
    parser.add_argument("--kda_num_scales", type=int, default=1,
                        help="Number of multi-scale state matrices (default: 1, use 2+ for multi-scale)")
    parser.add_argument("--kda_use_learned_init", action="store_false", default=True,
                        help="Disable learned state initialization (enabled by default)")
    parser.add_argument("--kda_use_residual", action="store_false", default=True,
                        help="Disable residual state updates (enabled by default)")
    parser.add_argument("--kda_use_adaptive_gates", action="store_false", default=True,
                        help="Disable adaptive context-aware gates (enabled by default)")
    parser.add_argument("--mla_use_rope", action="store_true", default=True,
                        help="Use RoPE in MLA layers")
    parser.add_argument("--mla_sparse_pattern", type=str, default="local_global",
                        choices=["local_global", "dilated", "block_sparse", "none"],
                        help="Sparse attention pattern for MLA (use 'none' to disable)")
    parser.add_argument("--mla_local_window", type=int, default=64,
                        help="Local attention window size")
    parser.add_argument("--mla_global_stride", type=int, default=4,
                        help="Global attention stride")
    parser.add_argument("--learn_ratio", action="store_true",
                        help="Learn KDA:MLA ratio adaptively")
    parser.add_argument("--use_long_context", action="store_true",
                        help="Use long-context optimizations (hierarchical + chunked)")
    parser.add_argument("--use_hierarchical", action="store_true", default=True,
                        help="Use hierarchical attention (fine + coarse levels)")
    parser.add_argument("--fine_window", type=int, default=128,
                        help="Local window size for fine-level attention")
    parser.add_argument("--coarse_stride", type=int, default=4,
                        help="Downsampling stride for coarse-level attention")
    parser.add_argument("--use_chunked", action="store_true",
                        help="Enable chunked processing for very long sequences")
    parser.add_argument("--chunk_size", type=int, default=2048,
                        help="Chunk size for chunked processing")
    parser.add_argument("--chunk_overlap", type=int, default=256,
                        help="Overlap between chunks")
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
                           use_kimi_linear=args.use_kimi_linear,
                           use_enhanced_kimi=args.use_enhanced_kimi,
                           kda_ratio=args.kda_ratio,
                           kda_num_scales=args.kda_num_scales,
                           kda_use_learned_init=args.kda_use_learned_init,
                           kda_use_residual=args.kda_use_residual,
                           kda_use_adaptive_gates=args.kda_use_adaptive_gates,
                           mla_use_rope=args.mla_use_rope,
                           mla_sparse_pattern=None if args.mla_sparse_pattern == "none" else args.mla_sparse_pattern,
                           mla_local_window=args.mla_local_window,
                           mla_global_stride=args.mla_global_stride,
                           learn_ratio=args.learn_ratio,
                           use_long_context=args.use_long_context,
                           use_hierarchical=args.use_hierarchical,
                           fine_window=args.fine_window,
                           coarse_stride=args.coarse_stride,
                           use_chunked=args.use_chunked,
                           chunk_size=args.chunk_size,
                           chunk_overlap=args.chunk_overlap,
                           use_subword_tokenization=args.use_subword, subword_model=args.subword_model)
    else:
        print("[Main] Running single training run\n")
        result = train_run(args.out, block_size=args.block_size, embed_dim=args.embed_dim, depth=args.depth,
                           num_heads=args.heads, dropout=args.dropout, lr=args.lr, batch_size=args.batch_size,
                           max_steps=args.max_steps, eval_interval=args.eval_interval,
                           early_stopping_patience=args.early_stopping_patience,
                           use_grpo=args.use_grpo, grpo_weight=args.grpo_weight, grpo_interval=args.grpo_interval,
                           grpo_group_M=args.grpo_M, grpo_beta_kl=args.grpo_beta_kl,
                           grpo_metrics=args.grpo_metrics, grpo_generation_length=args.grpo_generation_length,
                           use_kimi_linear=args.use_kimi_linear,
                           use_enhanced_kimi=args.use_enhanced_kimi,
                           kda_ratio=args.kda_ratio,
                           kda_num_scales=args.kda_num_scales,
                           kda_use_learned_init=args.kda_use_learned_init,
                           kda_use_residual=args.kda_use_residual,
                           kda_use_adaptive_gates=args.kda_use_adaptive_gates,
                           mla_use_rope=args.mla_use_rope,
                           mla_sparse_pattern=None if args.mla_sparse_pattern == "none" else args.mla_sparse_pattern,
                           mla_local_window=args.mla_local_window,
                           mla_global_stride=args.mla_global_stride,
                           learn_ratio=args.learn_ratio,
                           use_long_context=args.use_long_context,
                           use_hierarchical=args.use_hierarchical,
                           fine_window=args.fine_window,
                           coarse_stride=args.coarse_stride,
                           use_chunked=args.use_chunked,
                           chunk_size=args.chunk_size,
                           chunk_overlap=args.chunk_overlap,
                           use_subword_tokenization=args.use_subword, subword_model=args.subword_model)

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


