# Long-Context Reasoning Module

A comprehensive, modular long-context reasoning module for extending transformer models to handle extremely long sequences (10k-100k+ tokens).

## Features

### 1. Advanced RoPE Extensions
- **YaRN (Yet another RoPE extensioN)**: Efficient context window extension with frequency-aware scaling
- **LongRoPE**: Non-uniform scaling for multi-million token contexts
- **NTK-Aware Interpolation**: Neural Tangent Kernel theory-based extrapolation
- **Position Interpolation**: Simple linear scaling

### 2. Memory Mechanisms
- **Recurrent Memory Transformer (RMT)**: Learned memory state that carries across segments
- **Transformer-XL**: Segment-level recurrence with hidden state carryover
- Enables theoretically infinite context by streaming through text

### 3. Lost-in-the-Middle Mitigation
- **Position Bias**: U-shaped bias to encourage attention to beginning and end positions
- **Directional Cues**: Support for adding directional hints in prompts
- Reduces the "lost in the middle" effect where models ignore middle portions of long inputs

### 4. Modular Design
- Can be added to any transformer model
- Works seamlessly with KIMI Linear architecture
- Configurable via `LongContextConfig`

## Quick Start

### Using with KIMI Transformer

```python
from experiments.attn_tinyshakespeare.kimi_long_context_reasoning import LongContextKimiTransformer
from experiments.attn_tinyshakespeare.long_context_reasoning import LongContextConfig

# Create configuration
config = LongContextConfig(
    rope_extension="yarn",  # Use YaRN
    training_length=2048,
    inference_length=8192,  # Extend to 8k tokens
    yarn_scale_factor=4.0,
    use_memory=True,
    memory_size=512,
    use_position_biasing=True,
)

# Create model
model = LongContextKimiTransformer(
    vocab_size=65,
    block_size=8192,
    embed_dim=256,
    depth=6,
    num_heads=8,
    lc_config=config,
)
```

### Adding to Any Model

```python
from experiments.attn_tinyshakespeare.long_context_reasoning import (
    add_long_context_reasoning,
    LongContextConfig,
)

# Your existing model
my_model = YourTransformerModel(...)

# Add long-context reasoning
config = LongContextConfig(
    rope_extension="yarn",
    training_length=2048,
    inference_length=8192,
    use_memory=True,
)

model_with_lc = add_long_context_reasoning(my_model, config)
```

## Configuration Options

### RoPE Extension Methods

- `"yarn"`: YaRN - Best for general-purpose extension (recommended)
- `"longrope"`: LongRoPE - Best for extreme lengths (1M+ tokens)
- `"ntk"`: NTK-Aware - Good for maintaining attention patterns
- `"pi"`: Position Interpolation - Simple linear scaling
- `"none"`: No RoPE extension

### Memory Strategies

- `"rmt"`: Recurrent Memory Transformer - Learned memory tokens
- `"transformer_xl"`: Transformer-XL - Segment-level recurrence

### Example Configurations

#### For 8k-16k Tokens
```python
config = LongContextConfig(
    rope_extension="yarn",
    training_length=2048,
    inference_length=8192,
    yarn_scale_factor=4.0,
    use_memory=True,
    memory_size=512,
    use_position_biasing=True,
)
```

#### For 32k-64k Tokens
```python
config = LongContextConfig(
    rope_extension="longrope",
    training_length=4096,
    inference_length=32768,
    use_memory=True,
    memory_size=1024,
    use_chunking=True,
    chunk_size=2048,
)
```

#### For 100k+ Tokens
```python
config = LongContextConfig(
    rope_extension="longrope",
    training_length=8192,
    inference_length=131072,
    use_memory=True,
    memory_size=2048,
    use_chunking=True,
    chunk_size=4096,
    chunk_overlap=512,
)
```

## Training

### Isolated Experiment

Run the isolated experiment script:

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

### Integration with Existing Training

The module integrates with the existing `train_run()` function. Modify your training script to use `LongContextKimiTransformer`:

```python
from experiments.attn_tinyshakespeare.kimi_long_context_reasoning import LongContextKimiTransformer
from experiments.attn_tinyshakespeare.long_context_reasoning import LongContextConfig

config = LongContextConfig(...)
model = LongContextKimiTransformer(..., lc_config=config)
```

## Architecture Details

### Long-Context KIMI Transformer

The `LongContextKimiTransformer` integrates:

1. **KDA (Kimi Delta Attention)**: Linear complexity attention for efficiency
2. **Long-Context RoPE**: Extended positional encodings via YaRN/LongRoPE/NTK
3. **Memory Mechanisms**: RMT or Transformer-XL style memory
4. **Position Bias**: Mitigates lost-in-the-middle effect

### How It Works

1. **RoPE Extension**: Rotates queries and keys using extended positional encodings
2. **Memory Update**: Maintains state across segments for infinite context
3. **Position Bias**: Adds bias to attention scores to favor beginning/end positions
4. **Chunking**: For very long sequences, processes in chunks with overlap

## Benchmarks and Evaluation

### Needle-in-a-Haystack Test

Test the model's ability to find specific information in long documents:

```python
# Create a long document with a "needle" sentence
haystack = "..." * 10000  # Long document
needle = "The answer is 42."  # Specific sentence
document = haystack[:5000] + needle + haystack[5000:]

# Test if model can find the needle
```

### Long-Range Dependencies

Test the model's ability to track references across long sequences:

```python
# Create sequence with long-range dependency
seq = "Alice said X. " * 1000 + "What did Alice say? " + "X"
# Model should be able to answer "X"
```

## Best Practices

### 1. Curriculum Learning
- Start with shorter sequences (2k tokens)
- Gradually increase to target length (8k, 16k, 32k)
- Fine-tune on full length

### 2. Memory Management
- Use chunking for sequences > 32k tokens
- Enable memory mechanisms for multi-segment processing
- Monitor memory usage and adjust `memory_size`

### 3. Position Bias
- Enable position biasing to mitigate lost-in-the-middle
- Adjust `position_bias_strength` based on your task
- Use directional cues in prompts when possible

### 4. RoPE Extension
- Use YaRN for general-purpose extension (recommended)
- Use LongRoPE for extreme lengths (1M+ tokens)
- Fine-tune after extending context window

## Limitations

1. **Computational Cost**: Longer contexts require more memory and compute
2. **Quality Degradation**: Performance may degrade at extreme lengths
3. **Training Data**: Need long-form training data matching target context length
4. **Positional Biases**: Models still favor beginning/end positions

## References

- YaRN: "YaRN: Efficient Context Window Extension of Large Language Models"
- LongRoPE: "LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens"
- NTK-Aware: "NTK-Aware Scaled RoPE allows LLaMA models to have extended (8k+) context size"
- RMT: "Recurrent Memory Transformer"
- Transformer-XL: "Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context"

## Examples

See `demo_long_context.py` for a complete working example.

## Support

For questions or issues, please refer to the main project documentation or open an issue.

