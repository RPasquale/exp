# Kimi Linear Attention Implementation

This directory contains an implementation of **Kimi Linear** attention architecture as described in:
- **Kimi Linear: An Expressive, Efficient Attention Architecture (MoonshotAI, 2025)**
- **Kimi K2: Open Agentic Intelligence (MoonshotAI, 2025)**

## Overview

Kimi Linear uses **Kimi Delta Attention (KDA)**, a linear attention mechanism with fine-grained per-channel gating that achieves:
- **Linear complexity** O(T) instead of O(T²) for sequence length
- **Better quality** than standard linear attention (Gated DeltaNet)
- **6× faster decoding** on long sequences (1M tokens)
- **75% reduction** in KV cache usage

### Key Components

1. **KimiDeltaAttention**: The core KDA module with:
   - Per-channel decay gates (α_t ∈ [0,1]^d_k)
   - Per-head learning rate gates (β_t)
   - Delta rule updates: S_t = (I - β_t k_t k_t^T) Diag(α_t) S_{t-1} + β_t k_t v_t^T

2. **HybridKimiLinearBlock**: Transformer block that can use either KDA or full attention (MLA)

3. **KimiLinearTransformer**: Full transformer with 3:1 KDA:MLA ratio (configurable)

## Usage

### Basic Training

Train with Kimi Linear architecture:

```bash
uv run python neural_network.py \
    --use_kimi_linear \
    --kda_ratio 3 \
    --block_size 256 \
    --embed_dim 256 \
    --depth 6 \
    --heads 8 \
    --batch_size 64 \
    --lr 3e-4 \
    --max_steps 1000
```

### With GRPO Training

Combine Kimi Linear with GRPO reinforcement learning:

```bash
uv run python neural_network.py \
    --use_kimi_linear \
    --use_grpo \
    --grpo_weight 0.3 \
    --grpo_interval 5 \
    --grpo_M 4
```

### Configuration Options

- `--use_kimi_linear`: Enable Kimi Linear architecture
- `--kda_ratio N`: Set KDA:MLA ratio (default 3, meaning 3 KDA layers per 1 full attention layer)
- All other standard training arguments work as before

## Architecture Details

### KDA Equation

The core KDA update is:

```
S_t = (I - β_t k_t k_t^T) Diag(α_t) S_{t-1} + β_t k_t v_t^T
o_t = S_t^T q_t
```

Where:
- **α_t**: Per-channel decay gate [B, T, D] → learnable forgetting per dimension
- **β_t**: Per-head learning rate gate [B, T, H] → delta rule update strength
- **S_t**: Associative memory state [B, D, D] (per head)

### Hybrid Architecture

The default configuration uses a **3:1 ratio**:
- 3 layers use KDA (linear, efficient)
- 1 layer uses full attention (MLA) for global connectivity

This pattern repeats throughout the network:
```
Layer 0: KDA
Layer 1: KDA
Layer 2: KDA
Layer 3: MLA (full attention)
Layer 4: KDA
Layer 5: KDA
...
```

### Current Implementation

- ✅ Sequential KDA (correct, easy to debug)
- ✅ Multi-head support
- ✅ Causal masking
- ✅ Integration with existing training infrastructure
- ✅ GRPO compatibility
- ⏳ Chunked/parallelized version (for future optimization)

## Performance Characteristics

Based on the paper:

| Metric | Standard Attention | Kimi Linear |
|--------|-------------------|-------------|
| **MMLU-Pro (4k)** | 47.2 | **51.0** |
| **RULER (128k)** | 81.3 | **84.3** |
| **Decoding Speed (1M ctx)** | 1× | **6.3×** |
| **KV Cache Usage** | 100% | **25%** |
| **Complexity** | O(T²d) | **O(Td²)** |

## Implementation Notes

### Current Version

- **Sequential processing**: The KDA update is computed sequentially per timestep
- This is correct but slower than the chunked version in the paper
- For production use, implement chunked/parallelized version (see paper Listing 1)

### Future Optimizations

1. **Chunked KDA**: Process in chunks of length C for parallel GPU execution
2. **WY representation**: Use Householder product for stable triangular updates
3. **UT Transform**: Reduce non-matmul FLOPs in triangular inverses
4. **QK-clip**: Add explicit QK-norm clipping for training stability (complementary to gradient clipping)

### Training Stability

The current implementation uses:
- Standard gradient clipping (`clip_grad_norm_`)
- MuonClip optimizer (already in your codebase)
- Layer normalization (standard in transformers)

The paper mentions **QK-clip** as an additional stability mechanism, but standard gradient clipping should work for most cases.

## Testing

Run the test suite:

```bash
uv run python -m experiments.attn_tinyshakespeare.test_kimi_linear
```

This verifies:
- ✅ KDA forward pass
- ✅ Full transformer forward/backward
- ✅ Gradient flow
- ✅ Multi-head correctness

## Integration with Existing Code

The implementation is fully integrated with:
- ✅ `train.py`: Training infrastructure
- ✅ `grpo_trainer.py`: GRPO reinforcement learning
- ✅ `optim_utils.py`: MuonClip optimizer
- ✅ `neural_network.py`: CLI entry point

## References

1. **Kimi Linear: An Expressive, Efficient Attention Architecture** (MoonshotAI, 2025)
   - Core KDA algorithm and chunked optimization

2. **Kimi K2: Open Agentic Intelligence** (MoonshotAI, 2025)
   - System integration, MuonClip optimizer, RLVR framework

3. **DeltaNet** (Gu et al., 2023)
   - Original delta rule formulation

4. **Gated DeltaNet (GDN)**
   - Scalar gating variant

## Questions or Issues?

- The sequential KDA is correct but not as optimized as the chunked version
- For very long sequences (>10k tokens), consider implementing chunked version
- The current implementation is suitable for experimentation and medium-length sequences

