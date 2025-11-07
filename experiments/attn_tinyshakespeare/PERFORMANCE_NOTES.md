# Performance Notes for Long-Context KIMI

## Why Training is Slow

The KDA (Kimi Delta Attention) mechanism is **inherently sequential** - each token's state depends on the previous token's state. This means:

- **4096 tokens × 8 heads = 32,768 sequential operations** per forward pass
- Each operation involves small matrix multiplications (not well-optimized on GPU)
- MPS (Metal Performance Shaders) may not be as optimized as CUDA for this pattern

## Current Bottlenecks

1. **Sequential Processing**: KDA must process tokens one-by-one
2. **Nested Loops**: Heads × Tokens = many small operations
3. **MPS Overhead**: Metal may not batch small operations efficiently
4. **Long Sequences**: 4096 tokens is long for sequential processing

## Optimization Strategies

### 1. Reduce Block Size for Training
```python
block_size=2048  # Instead of 4096
```
- **2× faster** (half the tokens to process)
- Still trains the model effectively
- Can extend context at inference time

### 2. Use Fewer Heads
```python
num_heads=4  # Instead of 8
```
- **2× faster** (half the heads to process)
- May slightly reduce model capacity

### 3. Use Chunked Processing
The code now processes in chunks of 128 tokens, which helps with GPU utilization.

### 4. Use Original KDA Implementation
The original `KimiDeltaAttention` might be more optimized. Consider using it directly and only adding RoPE on top.

### 5. Train on Shorter Sequences, Extend at Inference
- Train with `block_size=2048`
- Use `lc_inference_length=4096` or higher at inference
- YaRN allows extending beyond training length

## Recommended Configuration for Speed

```python
train_run(
    block_size=2048,      # Smaller for training speed
    batch_size=8,         # Larger batch with smaller sequences
    num_heads=4,          # Fewer heads (optional)
    lc_training_length=2048,
    lc_inference_length=4096,  # Can extend at inference
    ...
)
```

## Expected Speed Improvements

| Configuration | Relative Speed |
|--------------|----------------|
| block_size=4096, num_heads=8 | 1× (baseline) |
| block_size=2048, num_heads=8 | ~2× faster |
| block_size=2048, num_heads=4 | ~4× faster |
| block_size=1024, num_heads=4 | ~8× faster |

## Future Optimizations

1. **Parallel KDA**: Implement chunked/parallelized KDA from the paper
2. **WY Representation**: Use Householder product for stable updates
3. **CUDA Kernels**: Custom CUDA kernels for KDA (if using CUDA)
4. **Mixed Precision**: Use FP16/BF16 for faster computation

## Note on MPS vs CUDA

MPS (Metal) may be slower than CUDA for:
- Many small sequential operations
- Complex nested loops
- Operations that don't map well to Metal's execution model

If you have access to CUDA, you may see better performance there.

