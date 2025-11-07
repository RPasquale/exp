# Efficient Attention Mechanisms: Grouped, Paged, Ring, and Sliding Window

## Overview

These attention mechanisms are designed to make transformer models more efficient, especially for long sequences. Each addresses different bottlenecks: memory usage, computation cost, or communication overhead in distributed settings.

---

## 1. Sliding Window Attention

### What It Is

**Sliding Window Attention** restricts each token to attend only to a local window of nearby tokens, rather than the entire sequence.

**Mathematical Formulation:**

For token at position $i$:
$$\text{Attn}(q_i, K, V) = \text{Softmax}\left(\frac{q_i K_{i-W:i+W}^T}{\sqrt{d}}\right) V_{i-W:i+W}$$

where $W$ is the window size.

### Advantages

1. **Linear Complexity**: $O(T \cdot W)$ instead of $O(T^2)$
   - Each token attends to $2W+1$ tokens instead of $T$
   - For $W=64$ and $T=32k$, this is ~500× faster

2. **Constant Memory**: $O(W)$ per token instead of $O(T)$
   - Memory doesn't grow with sequence length
   - Enables very long sequences (100k+ tokens)

3. **Local Patterns**: Captures local dependencies effectively
   - Most language patterns are local (next few words)
   - Works well for tasks like language modeling

4. **Simple Implementation**: Easy to implement with masking

### Limitations

- **No Global Context**: Can't attend to distant tokens
- **Information Bottleneck**: Information must propagate through multiple layers
- **Fixed Window**: Window size is hyperparameter (not adaptive)

### Use Cases

- **Long Document Processing**: Summarization, question answering
- **Streaming Applications**: Real-time text generation
- **Memory-Constrained Devices**: Mobile, edge devices

### Example Implementation

```python
def sliding_window_attention(q, k, v, window_size=64):
    """
    q, k, v: [B, T, H, D]
    """
    B, T, H, D = q.shape
    attn_scores = torch.zeros(B, H, T, T, device=q.device)
    
    for i in range(T):
        start = max(0, i - window_size // 2)
        end = min(T, i + window_size // 2 + 1)
        attn_scores[:, :, i, start:end] = (q[:, i] @ k[:, start:end].transpose(-2, -1)) / math.sqrt(D)
    
    attn = F.softmax(attn_scores, dim=-1)
    return attn @ v
```

---

## 2. Grouped Query Attention (GQA)

### What It Is

**Grouped Query Attention** reduces the number of key-value heads while keeping query heads the same. Multiple query heads share the same key-value pair.

**Mathematical Formulation:**

Standard MHA: $H_q = H_k = H_v = H$ (all equal)
GQA: $H_q = H$, but $H_k = H_v = G$ where $G < H$

Each group of $H/G$ query heads shares one key-value head.

### Advantages

1. **Reduced Memory**: KV cache is $G/H$ times smaller
   - For $H=32, G=8$: 4× smaller KV cache
   - Critical for long sequences and inference

2. **Faster Inference**: Less computation in attention
   - Fewer key-value projections
   - Lower memory bandwidth

3. **Minimal Quality Loss**: Query heads still provide diversity
   - Keys/values can be shared without much degradation
   - Proven effective in LLaMA-2, Mistral

4. **Backward Compatible**: Can convert standard MHA to GQA
   - Average or learn to combine query heads into groups

### Limitations

- **Slight Quality Trade-off**: May lose some expressiveness
- **Group Size Tuning**: Need to choose optimal $G$

### Use Cases

- **Large Language Models**: LLaMA-2, Mistral use GQA
- **Long Context Inference**: When KV cache is bottleneck
- **Memory-Efficient Serving**: Reducing server memory costs

### Example Implementation

```python
class GroupedQueryAttention(nn.Module):
    def __init__(self, embed_dim, num_query_heads, num_kv_heads):
        super().__init__()
        self.num_query_heads = num_query_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = embed_dim // num_query_heads
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, num_kv_heads * self.head_dim)
        self.v_proj = nn.Linear(embed_dim, num_kv_heads * self.head_dim)
        
    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.num_query_heads, self.head_dim)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim)
        
        # Expand k, v to match q heads (broadcasting)
        k = k.repeat_interleave(self.num_query_heads // self.num_kv_heads, dim=2)
        v = v.repeat_interleave(self.num_query_heads // self.num_kv_heads, dim=2)
        
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)
        return (attn @ v).view(B, T, C)
```

---

## 3. Paged Attention (vLLM)

### What It Is

**Paged Attention** is a memory management technique for KV caches, inspired by OS paging. It stores KV caches in non-contiguous pages, allowing efficient memory allocation and sharing.

### Key Concepts

1. **Physical Pages**: Fixed-size memory blocks (e.g., 16 tokens each)
2. **Logical Blocks**: Sequence blocks that map to physical pages
3. **Page Table**: Maps logical blocks to physical pages
4. **Sharing**: Multiple sequences can share pages (for shared prefixes)

### Advantages

1. **Eliminates Internal Fragmentation**: No wasted memory from padding
   - Standard KV cache: Allocate full sequence length (wasteful)
   - Paged: Allocate only what's needed

2. **Efficient Memory Sharing**: Shared prefixes use same pages
   - Batch inference: "The quick brown" shared across samples
   - Saves 10-100× memory in some cases

3. **Dynamic Allocation**: Memory grows with sequence length
   - No need to pre-allocate maximum length
   - Better for variable-length sequences

4. **Higher Throughput**: More sequences fit in GPU memory
   - 2-4× more concurrent requests
   - Critical for serving LLMs

### Limitations

- **Complexity**: Requires careful memory management
- **Overhead**: Page table lookups add small overhead
- **Implementation**: More complex than standard attention

### Use Cases

- **LLM Serving**: vLLM uses paged attention
- **Batch Inference**: When sequences share prefixes
- **Variable-Length Sequences**: Dynamic memory allocation

### Example Concept

```
Standard KV Cache:
Sequence 1: [tokens 0-100] → Allocate 100 slots (even if only 50 used)
Sequence 2: [tokens 0-100] → Allocate 100 slots (even if only 50 used)
Total: 200 slots allocated, but only 100 used → 50% waste

Paged KV Cache:
Sequence 1: [tokens 0-50] → Allocate 2 pages (32 tokens each)
Sequence 2: [tokens 0-50] → Share same 2 pages (shared prefix)
Total: 2 pages allocated, 0 waste, 50% memory saved
```

---

## 4. Ring Attention

### What It Is

**Ring Attention** is a distributed attention algorithm that partitions sequences across multiple devices in a ring topology. Each device processes a chunk and passes results to the next device.

### Algorithm

1. **Partition**: Split sequence into $P$ chunks (one per device)
2. **Ring Pass**: Each device:
   - Computes attention for its chunk
   - Sends results to next device
   - Receives results from previous device
3. **Aggregate**: Combine results from all devices

### Advantages

1. **Scales to Any Length**: Sequence length independent of device memory
   - 1M tokens across 8 GPUs = 125k tokens per GPU
   - Can theoretically scale to billions of tokens

2. **Constant Memory per Device**: Each device only sees $T/P$ tokens
   - Memory doesn't grow with total sequence length
   - Only depends on chunk size

3. **Efficient Communication**: Ring topology minimizes communication
   - Each device only communicates with neighbors
   - Overlaps computation and communication

4. **No Central Bottleneck**: Fully distributed (no master node)

### Limitations

- **Communication Overhead**: Requires fast inter-device links
- **Latency**: Multiple passes add latency
- **Complexity**: More complex than single-device attention

### Use Cases

- **Extremely Long Sequences**: 100k+ tokens
- **Multi-GPU Training**: Distributed training of long-context models
- **Research**: Exploring very long context capabilities

### Example Concept

```
4 GPUs, 1000 token sequence:

GPU 0: tokens 0-249    → Compute → Send to GPU 1
GPU 1: tokens 250-499 → Compute → Send to GPU 2
GPU 2: tokens 500-749 → Compute → Send to GPU 3
GPU 3: tokens 750-999 → Compute → Send to GPU 0

After ring pass, each GPU has partial results
→ Aggregate to get full attention
```

---

## Comparison Table

| Mechanism | Complexity | Memory | Use Case | Best For |
|-----------|-----------|--------|----------|----------|
| **Sliding Window** | $O(TW)$ | $O(W)$ | Long sequences | Local patterns, streaming |
| **GQA** | $O(T^2)$ | $O(TG)$ | Inference | KV cache reduction |
| **Paged** | $O(T^2)$ | $O(T)$ (efficient) | Serving | Batch inference, sharing |
| **Ring** | $O(T^2/P)$ | $O(T/P)$ per device | Distributed | Extremely long sequences |

---

## Combining Mechanisms

These can be combined for maximum efficiency:

### Example: Ring + Sliding Window

```python
# Ring attention with sliding window per device
# Each device processes T/P tokens with window W
# Total complexity: O((T/P) * W * P) = O(TW)
# Memory per device: O(W) instead of O(T/P)
```

### Example: GQA + Paged Attention

```python
# vLLM uses both:
# - GQA: Reduces KV heads (8 instead of 32)
# - Paged: Efficient memory allocation
# Result: 4× smaller KV cache + efficient allocation
```

### Example: All Combined

```python
# Ultimate efficiency:
# - Ring: Distribute across GPUs
# - Sliding Window: Local attention per GPU
# - GQA: Fewer KV heads
# - Paged: Efficient memory management
# Result: Can handle 1M+ token sequences efficiently
```

---

## When to Use Each

### Use **Sliding Window** when:
- ✅ Sequences are very long (10k+ tokens)
- ✅ Local patterns are sufficient
- ✅ Memory is constrained
- ✅ Real-time/streaming applications

### Use **GQA** when:
- ✅ Inference is the bottleneck
- ✅ KV cache memory is limiting
- ✅ Want to maintain quality with less memory
- ✅ Serving LLMs at scale

### Use **Paged Attention** when:
- ✅ Batch inference with shared prefixes
- ✅ Variable-length sequences
- ✅ Memory fragmentation is an issue
- ✅ Serving multiple requests concurrently

### Use **Ring Attention** when:
- ✅ Extremely long sequences (100k+ tokens)
- ✅ Multiple GPUs available
- ✅ Research/exploration of long context
- ✅ Memory per device is limited

---

## Implementation Notes

### Sliding Window
- Easy to implement with attention masks
- Can use Flash Attention for efficiency
- Window size is hyperparameter (typically 64-512)

### GQA
- Convert existing MHA by averaging query heads
- Or learn grouping with additional parameters
- Group size typically 2-8 (e.g., 32 heads → 8 groups)

### Paged Attention
- Requires custom CUDA kernels (vLLM implementation)
- Complex memory management
- Best to use existing library (vLLM)

### Ring Attention
- Requires distributed communication (NCCL)
- Overlap computation and communication
- More complex but scales well

---

## Performance Benchmarks (Approximate)

| Method | Sequence Length | Memory | Speed | Quality |
|--------|----------------|--------|-------|---------|
| Standard Attention | 2k | 100% | 1× | 100% |
| Sliding Window (W=64) | 32k | 3% | 50× | 95% |
| GQA (8 groups) | 2k | 25% | 1.2× | 98% |
| Paged Attention | 2k | 60% | 1× | 100% |
| Ring (8 GPUs) | 256k | 12.5% per GPU | 0.8× | 100% |

*Note: Benchmarks are approximate and depend on hardware, model size, and implementation.*

---

## References

1. **Sliding Window**: "Longformer: The Long-Document Transformer" (Beltagy et al., 2020)
2. **GQA**: "GQA: Training Generalized Query Transformers" (Ainslie et al., 2023)
3. **Paged Attention**: "Efficient Memory Management for Large Language Model Serving with PagedAttention" (vLLM, 2023)
4. **Ring Attention**: "Ring Attention with Blockwise Transformers" (Liu et al., 2023)

---

*This document provides a comprehensive overview of efficient attention mechanisms. Each has its place depending on your specific constraints: memory, computation, sequence length, and hardware setup.*

