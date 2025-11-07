#!/usr/bin/env python3
"""
Simple script to train KIMI with Long-Context Reasoning

Usage:
    # From project root:
    python -m experiments.attn_tinyshakespeare.train_lc_kimi
    
    # Or directly:
    cd experiments/attn_tinyshakespeare
    python train_lc_kimi.py
"""

import sys
import os

# Add project root to path for imports
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Now we can import using absolute path
from experiments.attn_tinyshakespeare.train import train_run

if __name__ == "__main__":
    train_run(
        output_dir="run/long_context_kimi",
        block_size=2048,  # Reduced for faster training (KDA is sequential)
        embed_dim=256,
        depth=6,
        num_heads=8,
        dropout=0.1,
        batch_size=8,  # Can use larger batch with smaller block size
        lr=3e-4,
        max_steps=5000,
        eval_interval=100,
        # Enable KIMI Linear
        use_kimi_linear=True,
        kda_ratio=3,
        # Enable long-context reasoning
        use_long_context_reasoning=True,
        lc_rope_extension="yarn",  # Use YaRN
        lc_training_length=2048,   # Train on 2k tokens
        lc_inference_length=2048,   # Match training length (can extend later)
        lc_use_memory=True,         # Enable memory
        lc_memory_size=256,        # Smaller memory size for MPS
        lc_use_position_biasing=True,  # Mitigate lost-in-the-middle
        # Disable multi-tokenization for simplicity (can enable if needed)
        use_multi_tokenization=False,
        # Enable WandB logging
        wandb_project="kimi-long-context",
        wandb_run_name="kimi-lc-reasoning",
    )

