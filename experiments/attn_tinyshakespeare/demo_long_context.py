"""
Demo script for Long-Context Reasoning Module

Demonstrates how to use the long-context reasoning module with KIMI or any other model.
"""

import torch
from .long_context_reasoning import LongContextConfig, LongContextReasoningModule
from .kimi_long_context_reasoning import LongContextKimiTransformer


def demo_long_context_reasoning():
    """Demonstrate long-context reasoning module."""
    print("=" * 60)
    print("Long-Context Reasoning Module Demo")
    print("=" * 60)
    
    # Create configuration
    config = LongContextConfig(
        rope_extension="yarn",  # Use YaRN for RoPE extension
        training_length=2048,
        inference_length=8192,  # Can extend to 8k tokens
        yarn_scale_factor=4.0,  # 4x extension
        yarn_alpha=1.0,
        yarn_beta=32.0,
        use_memory=True,
        memory_size=512,
        memory_update_strategy="rmt",
        use_position_biasing=True,
        position_bias_strength=0.1,
    )
    
    print("\nConfiguration:")
    print(f"  RoPE Extension: {config.rope_extension}")
    print(f"  Training Length: {config.training_length}")
    print(f"  Inference Length: {config.inference_length}")
    print(f"  Memory: {'Enabled' if config.use_memory else 'Disabled'}")
    print(f"  Position Bias: {'Enabled' if config.use_position_biasing else 'Disabled'}")
    
    # Create model
    vocab_size = 65
    block_size = 8192  # Can handle 8k tokens
    
    print(f"\nCreating KIMI model with long-context reasoning...")
    print(f"  Vocab size: {vocab_size}")
    print(f"  Block size: {block_size}")
    
    model = LongContextKimiTransformer(
        vocab_size=vocab_size,
        block_size=block_size,
        embed_dim=256,
        depth=6,
        num_heads=8,
        dropout=0.1,
        kda_ratio=3,
        lc_config=config,
    )
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    
    # Test with different sequence lengths
    device = torch.device("cpu")  # Use CPU for demo
    model = model.to(device)
    model.eval()
    
    print("\n" + "=" * 60)
    print("Testing with different sequence lengths:")
    print("=" * 60)
    
    test_lengths = [512, 2048, 4096, 8192]
    
    for seq_len in test_lengths:
        print(f"\nSequence length: {seq_len}")
        
        # Create random input
        idx = torch.randint(0, vocab_size, (1, seq_len), device=device)
        targets = torch.randint(0, vocab_size, (1, seq_len), device=device)
        
        try:
            with torch.no_grad():
                logits, loss = model(idx, targets)
            
            print(f"  ✓ Success! Output shape: {logits.shape}")
            print(f"  Loss: {loss.item():.4f}")
        except Exception as e:
            print(f"  ✗ Error: {e}")
    
    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)
    
    print("\nTo use with your own model:")
    print("""
    from long_context_reasoning import LongContextConfig, add_long_context_reasoning
    
    # Create your model
    my_model = YourTransformerModel(...)
    
    # Add long-context reasoning
    config = LongContextConfig(
        rope_extension="yarn",
        training_length=2048,
        inference_length=8192,
        use_memory=True,
    )
    
    model_with_lc = add_long_context_reasoning(my_model, config)
    """)


if __name__ == "__main__":
    demo_long_context_reasoning()

