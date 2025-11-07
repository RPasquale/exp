"""
Training script for KIMI with Long-Context Reasoning

Isolated experiment to train KIMI transformer with long-context capabilities.
This script demonstrates how to use the long-context reasoning module.
"""

import os
import argparse
from typing import Optional

import torch

from .train import train_run, get_device
from .long_context_reasoning import LongContextConfig
from .kimi_long_context_reasoning import LongContextKimiTransformer


def main():
    parser = argparse.ArgumentParser(description="Train KIMI with Long-Context Reasoning")
    
    # Model architecture
    parser.add_argument("--vocab_size", type=int, default=65, help="Vocabulary size")
    parser.add_argument("--block_size", type=int, default=8192, help="Maximum sequence length")
    parser.add_argument("--embed_dim", type=int, default=256, help="Embedding dimension")
    parser.add_argument("--depth", type=int, default=6, help="Number of transformer blocks")
    parser.add_argument("--num_heads", type=int, default=8, help="Number of attention heads")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate")
    parser.add_argument("--kda_ratio", type=int, default=3, help="KDA:MLA ratio (3:1)")
    
    # Long-context configuration
    parser.add_argument("--rope_extension", type=str, default="yarn",
                       choices=["yarn", "longrope", "ntk", "pi", "none"],
                       help="RoPE extension method")
    parser.add_argument("--training_length", type=int, default=2048,
                       help="Context length used during training")
    parser.add_argument("--inference_length", type=int, default=8192,
                       help="Context length for inference (can be extended)")
    parser.add_argument("--yarn_scale_factor", type=float, default=1.0,
                       help="YaRN scale factor")
    parser.add_argument("--yarn_alpha", type=float, default=1.0, help="YaRN alpha")
    parser.add_argument("--yarn_beta", type=float, default=32.0, help="YaRN beta")
    
    # Memory mechanism
    parser.add_argument("--use_memory", action="store_true", default=True,
                       help="Enable recurrent memory")
    parser.add_argument("--memory_size", type=int, default=512,
                       help="Memory vector size")
    parser.add_argument("--memory_strategy", type=str, default="rmt",
                       choices=["rmt", "transformer_xl"],
                       help="Memory update strategy")
    
    # Lost-in-the-middle mitigation
    parser.add_argument("--use_position_biasing", action="store_true", default=True,
                       help="Add position bias to attention")
    parser.add_argument("--position_bias_strength", type=float, default=0.1,
                       help="Strength of position bias")
    
    # Training
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--max_steps", type=int, default=5000, help="Maximum training steps")
    parser.add_argument("--eval_interval", type=int, default=100, help="Evaluation interval")
    parser.add_argument("--output_dir", type=str, default="run/long_context_kimi",
                       help="Output directory")
    
    # WandB
    parser.add_argument("--wandb_project", type=str, default=None,
                       help="WandB project name")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                       help="WandB run name")
    
    args = parser.parse_args()
    
    # Create long-context configuration
    lc_config = LongContextConfig(
        rope_extension=args.rope_extension,
        training_length=args.training_length,
        inference_length=args.inference_length,
        yarn_scale_factor=args.yarn_scale_factor,
        yarn_alpha=args.yarn_alpha,
        yarn_beta=args.yarn_beta,
        use_memory=args.use_memory,
        memory_size=args.memory_size,
        memory_update_strategy=args.memory_strategy,
        use_position_biasing=args.use_position_biasing,
        position_bias_strength=args.position_bias_strength,
    )
    
    print("=" * 60)
    print("KIMI Long-Context Reasoning Experiment")
    print("=" * 60)
    print(f"Model: KIMI Transformer with Long-Context Reasoning")
    print(f"Architecture: embed_dim={args.embed_dim}, depth={args.depth}, heads={args.num_heads}")
    print(f"Context: training={args.training_length}, inference={args.inference_length}")
    print(f"RoPE Extension: {args.rope_extension}")
    print(f"Memory: {'Enabled' if args.use_memory else 'Disabled'} ({args.memory_strategy})")
    print(f"Position Bias: {'Enabled' if args.use_position_biasing else 'Disabled'}")
    print("=" * 60)
    
    # Create model directly (we'll integrate with train_run later)
    device = get_device()
    
    model = LongContextKimiTransformer(
        vocab_size=args.vocab_size,
        block_size=args.block_size,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        dropout=args.dropout,
        kda_ratio=args.kda_ratio,
        lc_config=lc_config,
    ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    
    # For now, use the standard train_run but with our model
    # In practice, you'd modify train_run to accept a custom model
    # Or create a custom training loop here
    
    print("\nTo train this model, integrate it with train_run() or create a custom training loop.")
    print("Example usage:")
    print("  python -m experiments.attn_tinyshakespeare.train_long_context_kimi \\")
    print("    --block_size 8192 --training_length 2048 --inference_length 8192 \\")
    print("    --rope_extension yarn --use_memory --use_position_biasing")


if __name__ == "__main__":
    main()

