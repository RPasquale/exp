"""
Run training for KIMI with Long-Context Reasoning

This script integrates LongContextKimiTransformer with the existing training infrastructure.
"""

import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.attn_tinyshakespeare.train import train_run
from experiments.attn_tinyshakespeare.long_context_reasoning import LongContextConfig


def main():
    """Train KIMI with long-context reasoning."""
    
    # Long-context configuration
    lc_config = LongContextConfig(
        rope_extension="yarn",  # Use YaRN for RoPE extension
        training_length=2048,   # Train on 2k tokens
        inference_length=8192,   # Can extend to 8k tokens
        yarn_scale_factor=4.0,   # 4x extension factor
        yarn_alpha=1.0,
        yarn_beta=32.0,
        use_memory=True,         # Enable recurrent memory
        memory_size=512,         # Memory vector size
        memory_update_strategy="rmt",  # RMT-style memory
        use_position_biasing=True,     # Mitigate lost-in-the-middle
        position_bias_strength=0.1,
    )
    
    # Override model creation in train_run to use LongContextKimiTransformer
    # We'll need to modify train_run or create a custom version
    # For now, let's create a wrapper that patches the model creation
    
    print("=" * 60)
    print("Training KIMI with Long-Context Reasoning")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  RoPE Extension: {lc_config.rope_extension}")
    print(f"  Training Length: {lc_config.training_length}")
    print(f"  Inference Length: {lc_config.inference_length}")
    print(f"  Memory: {'Enabled' if lc_config.use_memory else 'Disabled'}")
    print(f"  Position Bias: {'Enabled' if lc_config.use_position_biasing else 'Disabled'}")
    print("=" * 60)
    
    # Import the long-context model
    from experiments.attn_tinyshakespeare.kimi_long_context_reasoning import LongContextKimiTransformer
    
    # Monkey-patch train_run to use our model
    # We'll create a custom training function
    def create_long_context_model(vocab_size, block_size, embed_dim, depth, num_heads, dropout, kda_ratio, **kwargs):
        """Create LongContextKimiTransformer instead of standard KIMI."""
        return LongContextKimiTransformer(
            vocab_size=vocab_size,
            block_size=block_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            dropout=dropout,
            kda_ratio=kda_ratio,
            lc_config=lc_config,
        )
    
    # Run training with long-context model
    # We need to modify train_run to accept a model factory
    # For now, let's call train_run and it will use standard KIMI
    # Then we'll need to manually replace the model
    
    # Actually, the cleanest approach is to modify train_run to check for a custom model
    # But since we can't easily do that, let's create a simplified training call
    
    # Use train_run with use_kimi_linear=True, then we'll need to patch it
    # Or better: create a custom training function
    
    print("\nNote: To fully integrate, modify train.py to support LongContextKimiTransformer")
    print("For now, you can use the model directly in a custom training loop.")
    print("\nExample usage:")
    print("""
    from experiments.attn_tinyshakespeare.kimi_long_context_reasoning import LongContextKimiTransformer
    from experiments.attn_tinyshakespeare.long_context_reasoning import LongContextConfig
    from experiments.attn_tinyshakespeare.data import load_tiny_shakespeare, CharTokenizer, make_splits
    from experiments.attn_tinyshakespeare.train import train_loop, evaluate, setup_optimizers, get_device
    
    # Create config
    lc_config = LongContextConfig(
        rope_extension="yarn",
        training_length=2048,
        inference_length=8192,
        use_memory=True,
        use_position_biasing=True,
    )
    
    # Create model
    device = get_device()
    model = LongContextKimiTransformer(
        vocab_size=65,
        block_size=8192,
        embed_dim=256,
        depth=6,
        num_heads=8,
        dropout=0.1,
        kda_ratio=3,
        lc_config=lc_config,
    ).to(device)
    
    # Load data and train (use existing train_run infrastructure)
    # ... rest of training code ...
    """)


if __name__ == "__main__":
    main()

