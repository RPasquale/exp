#!/usr/bin/env python3
"""
Run training for KIMI with Long-Context Reasoning

Run this directly:
    cd experiments/attn_tinyshakespeare
    python run_train_lc.py
    
Or from project root:
    python experiments/attn_tinyshakespeare/run_train_lc.py
"""

import sys
import os

# Add project root to path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import after path is set
from experiments.attn_tinyshakespeare.train import train_run

if __name__ == "__main__":
    print("=" * 60)
    print("Training KIMI with Long-Context Reasoning")
    print("=" * 60)
    
    train_run(
        output_dir="run/long_context_kimi",
        block_size=4096,  # Start with 4k tokens
        embed_dim=256,
        depth=6,
        num_heads=8,
        dropout=0.1,
        batch_size=4,  # Smaller batch for MPS memory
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
        lc_inference_length=4096,   # Can extend to 4k tokens
        lc_use_memory=True,         # Enable memory
        lc_memory_size=256,         # Smaller memory size
        lc_use_position_biasing=True,  # Mitigate lost-in-the-middle
        # Disable multi-tokenization for simplicity
        use_multi_tokenization=False,
    )

