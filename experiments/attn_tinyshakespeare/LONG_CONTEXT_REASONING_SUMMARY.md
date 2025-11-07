# Long-Context Reasoning Module - Implementation Summary

## Overview

A comprehensive, modular long-context reasoning module has been added to the `attn_tinyshakespeare` experiment. This module implements state-of-the-art techniques for extending context windows and improving reasoning over long sequences (10k-100k+ tokens).

## Files Created

### 1. `long_context_reasoning.py`
**Core module with all long-context techniques**

- **RoPE Extensions**:
  - `YaRNRoPE`: YaRN (Yet another RoPE extensioN) - efficient context extension
  - `LongRoPE`: Non-uniform scaling for multi-million token contexts
  - `NTKAwareRoPE`: NTK-aware interpolation based on Neural Tangent Kernel theory
  - Standard RoPE building and application utilities

- **Memory Mechanisms**:
  - `RecurrentMemory`: RMT-style learned memory tokens
  - `TransformerXLMemory`: Transformer-XL style segment-level recurrence

- **Lost-in-the-Middle Mitigation**:
  - `PositionBias`: U-shaped position bias to encourage attention to beginning/end

- **Main Module**:
  - `LongContextReasoningModule`: Modular wrapper that combines all techniques
  - `add_long_context_reasoning()`: Function to add long-context to any model

### 2. `kimi_long_context_reasoning.py`
**KIMI-specific integration**

- `LongContextKimiDeltaAttention`: KDA with long-context RoPE and position bias
- `LongContextMultiHeadAttention`: Standard attention with long-context reasoning
- `LongContextKimiBlock`: Transformer block with long-context capabilities
- `LongContextKimiTransformer`: Full KIMI transformer with long-context reasoning

### 3. `train_long_context_kimi.py`
**Isolated training script**

Command-line script for training KIMI with long-context reasoning. Includes:
- Configuration via command-line arguments
- Integration with existing training infrastructure
- Support for all long-context features

### 4. `demo_long_context.py`
**Demonstration script**

Shows how to:
- Create and configure long-context models
- Test with different sequence lengths
- Use the module with custom models

### 5. `README_LONG_CONTEXT.md`
**Comprehensive documentation**

Complete guide covering:
- Features and capabilities
- Configuration options
- Usage examples
- Best practices
- Training strategies

## Key Features

### 1. Modular Design
The module can be added to any transformer model, not just KIMI:

```python
from long_context_reasoning import add_long_context_reasoning, LongContextConfig

config = LongContextConfig(rope_extension="yarn", ...)
model_with_lc = add_long_context_reasoning(your_model, config)
```

### 2. Multiple RoPE Extension Methods
- **YaRN** (recommended): Efficient, frequency-aware scaling
- **LongRoPE**: For extreme lengths (1M+ tokens)
- **NTK-Aware**: Maintains attention patterns
- **Position Interpolation**: Simple linear scaling

### 3. Memory Mechanisms
- **RMT**: Learned memory tokens that carry across segments
- **Transformer-XL**: Segment-level recurrence
- Enables theoretically infinite context

### 4. Lost-in-the-Middle Mitigation
- Position bias to favor beginning/end positions
- Configurable strength and bias types
- Reduces the effect where models ignore middle portions

## Usage Examples

### Basic Usage with KIMI

```python
from kimi_long_context_reasoning import LongContextKimiTransformer
from long_context_reasoning import LongContextConfig

config = LongContextConfig(
    rope_extension="yarn",
    training_length=2048,
    inference_length=8192,
    use_memory=True,
    use_position_biasing=True,
)

model = LongContextKimiTransformer(
    vocab_size=65,
    block_size=8192,
    embed_dim=256,
    depth=6,
    num_heads=8,
    lc_config=config,
)
```

### Training

```bash
python -m experiments.attn_tinyshakespeare.train_long_context_kimi \
    --block_size 8192 \
    --training_length 2048 \
    --inference_length 8192 \
    --rope_extension yarn \
    --use_memory \
    --use_position_biasing \
    --batch_size 8 \
    --max_steps 5000
```

### Adding to Existing Models

The module is designed to work with the existing training infrastructure. You can:

1. **Use directly**: Import `LongContextKimiTransformer` in your training script
2. **Wrap existing models**: Use `add_long_context_reasoning()` to add capabilities
3. **Custom integration**: Use `LongContextReasoningModule` directly in custom architectures

## Integration Points

### With Existing Training Script

The module integrates with `train.py`'s `train_run()` function. To use:

1. Import the model:
```python
from kimi_long_context_reasoning import LongContextKimiTransformer
from long_context_reasoning import LongContextConfig
```

2. Create configuration:
```python
lc_config = LongContextConfig(
    rope_extension="yarn",
    training_length=2048,
    inference_length=8192,
    ...
)
```

3. Create model (modify `train_run()` to accept custom model or use directly):
```python
model = LongContextKimiTransformer(..., lc_config=lc_config)
```

### With KIMI Backbone

The module is specifically designed to work with KIMI:
- Integrates with `KimiDeltaAttention` (KDA)
- Works with hybrid KDA:MLA architecture
- Maintains linear complexity of KDA
- Adds RoPE to both KDA and MLA blocks

## Configuration Guide

### For Different Context Lengths

**8k-16k tokens:**
```python
LongContextConfig(
    rope_extension="yarn",
    training_length=2048,
    inference_length=8192,
    use_memory=True,
    memory_size=512,
)
```

**32k-64k tokens:**
```python
LongContextConfig(
    rope_extension="longrope",
    training_length=4096,
    inference_length=32768,
    use_memory=True,
    memory_size=1024,
    use_chunking=True,
)
```

**100k+ tokens:**
```python
LongContextConfig(
    rope_extension="longrope",
    training_length=8192,
    inference_length=131072,
    use_memory=True,
    memory_size=2048,
    use_chunking=True,
    chunk_size=4096,
)
```

## Technical Details

### RoPE Extension Implementation

- **YaRN**: Scales frequencies non-uniformly, preserving low frequencies better
- **LongRoPE**: Per-dimension scaling factors for non-uniform extension
- **NTK-Aware**: Adjusts base frequency based on NTK theory

### Memory Mechanisms

- **RMT**: Maintains learned memory tokens that are updated from sequence summaries
- **Transformer-XL**: Carries hidden states from previous segments

### Position Bias

- U-shaped bias: High at beginning and end, low in middle
- Configurable strength and bias type
- Applied to attention scores before softmax

## Testing

Run the demo to test:

```bash
python -m experiments.attn_tinyshakespeare.demo_long_context
```

Or test programmatically:

```python
from demo_long_context import demo_long_context_reasoning
demo_long_context_reasoning()
```

## Next Steps

1. **Train a model**: Use `train_long_context_kimi.py` or integrate with existing training
2. **Evaluate**: Test on long-context benchmarks (needle-in-haystack, etc.)
3. **Fine-tune**: Adjust configuration based on your specific use case
4. **Extend**: Add custom memory mechanisms or RoPE extensions as needed

## References

The implementation is based on:
- YaRN paper: "YaRN: Efficient Context Window Extension of Large Language Models"
- LongRoPE paper: "LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens"
- NTK-Aware: "NTK-Aware Scaled RoPE allows LLaMA models to have extended (8k+) context size"
- RMT: "Recurrent Memory Transformer"
- Transformer-XL: "Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context"

## Support

For questions or issues:
1. Check `README_LONG_CONTEXT.md` for detailed documentation
2. Review `demo_long_context.py` for usage examples
3. Examine the code in `long_context_reasoning.py` for implementation details

