"""
Quick test script to verify Kimi Linear implementation works correctly.
"""

import torch
from .kimi_linear import KimiDeltaAttention, KimiLinearTransformer


def test_kda_forward():
    """Test that KDA forward pass works without errors."""
    print("Testing KimiDeltaAttention forward pass...")
    B, T, C = 2, 10, 64
    num_heads = 4
    
    kda = KimiDeltaAttention(embed_dim=C, num_heads=num_heads, dropout=0.0)
    x = torch.randn(B, T, C)
    
    # Forward pass
    out = kda(x)
    assert out.shape == (B, T, C), f"Expected shape {(B, T, C)}, got {out.shape}"
    print(f"✓ KDA forward pass: input {x.shape} -> output {out.shape}")
    
    # Test with causal mask
    causal_mask = torch.tril(torch.ones(T, T)).unsqueeze(0).unsqueeze(0)
    out_masked = kda(x, causal_mask)
    assert out_masked.shape == (B, T, C)
    print(f"✓ KDA with causal mask: {out_masked.shape}")


def test_kimi_linear_transformer():
    """Test full KimiLinearTransformer."""
    print("\nTesting KimiLinearTransformer...")
    vocab_size = 100
    block_size = 32
    B, T = 2, 16
    
    model = KimiLinearTransformer(
        vocab_size=vocab_size,
        block_size=block_size,
        embed_dim=128,
        depth=4,
        num_heads=4,
        dropout=0.0,
        kda_ratio=3,  # 3 KDA : 1 MLA
    )
    
    # Forward pass
    idx = torch.randint(0, vocab_size, (B, T))
    targets = torch.randint(0, vocab_size, (B, T))
    
    logits, loss = model(idx, targets)
    assert logits.shape == (B, T, vocab_size), f"Expected {(B, T, vocab_size)}, got {logits.shape}"
    assert loss is not None and loss.item() > 0, "Loss should be positive"
    print(f"✓ Forward pass: logits {logits.shape}, loss {loss.item():.4f}")
    
    # Test without targets
    logits_no_target, loss_no_target = model(idx, None)
    assert logits_no_target.shape == (B, T, vocab_size)
    assert loss_no_target is None
    print(f"✓ Forward pass (no targets): logits {logits_no_target.shape}")
    
    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"✓ Model parameters: {n_params:,} ({n_params/1e6:.2f}M)")


def test_gradient_flow():
    """Test that gradients flow correctly."""
    print("\nTesting gradient flow...")
    vocab_size = 50
    block_size = 16
    B, T = 2, 8
    
    model = KimiLinearTransformer(
        vocab_size=vocab_size,
        block_size=block_size,
        embed_dim=64,
        depth=2,
        num_heads=2,
        dropout=0.0,
    )
    
    idx = torch.randint(0, vocab_size, (B, T))
    targets = torch.randint(0, vocab_size, (B, T))
    
    logits, loss = model(idx, targets)
    loss.backward()
    
    # Check that gradients exist
    has_grad = False
    for name, param in model.named_parameters():
        if param.grad is not None:
            has_grad = True
            grad_norm = param.grad.norm().item()
            if grad_norm > 0:
                break
    
    assert has_grad, "No gradients found!"
    print(f"✓ Gradients flow correctly (grad norm: {grad_norm:.6f})")


if __name__ == "__main__":
    print("=" * 60)
    print("Kimi Linear Implementation Test")
    print("=" * 60)
    
    try:
        test_kda_forward()
        test_kimi_linear_transformer()
        test_gradient_flow()
        
        print("\n" + "=" * 60)
        print("✓ All tests passed!")
        print("=" * 60)
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()

