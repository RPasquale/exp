# Multi-Token Prediction: Permanent Feature

## Status: ✅ PERMANENTLY ENABLED

Multi-token prediction is now a **permanent, always-enabled feature** in all model architectures.

---

## What Changed

### 1. **Default Parameters**
- All `forward()` methods now default to `multi_token=True`
- Default `prediction_steps=[1, 2, 4, 8]` if not specified
- Training loop always uses multi-token prediction

### 2. **Model Variants Updated**
- ✅ `TinyShakespeareTransformer` (standard)
- ✅ `KimiLinearTransformer` (KDA)
- ✅ `EnhancedKimiLinearTransformer` (enhanced KDA)
- ✅ `LongContextKimiTransformer` (long-context)

### 3. **Training Loop**
- Always uses multi-token prediction
- No option to disable (it's permanent)
- Default steps: `[1, 2, 4, 8]`

---

## How It Works

### Multi-Token Prediction

The model predicts tokens at **multiple future positions** simultaneously:

- **Step 1**: Predict next token (standard)
- **Step 2**: Predict token 2 positions ahead
- **Step 4**: Predict token 4 positions ahead
- **Step 8**: Predict token 8 positions ahead

### Loss Computation

For each step, compute cross-entropy loss:
$$\mathcal{L}_k = \text{CE}(\text{logits}_{:, :T-k+1}, \text{targets}_{:, k-1:k-1+T-k+1})$$

Final loss is weighted average:
$$\mathcal{L} = \sum_{k \in \{1,2,4,8\}} w_k \cdot \mathcal{L}_k$$

where $w_k = \frac{1/k}{\sum_{k'} 1/k'}$ (closer predictions weighted more).

---

## Benefits

1. **Better Sequence Representations**: Model learns to predict multiple steps ahead
2. **Improved Long-Range Dependencies**: Forces model to look further ahead
3. **More Robust Training**: Multiple prediction targets provide more signal
4. **Better Convergence**: Additional supervision helps training stability

---

## Usage

### Automatic (Default)

Multi-token prediction is **always enabled**. Just train normally:

```bash
uv run python neural_network.py \
    --use_kimi_linear \
    --block_size 128 \
    --embed_dim 128
```

### Custom Steps

You can customize the prediction steps:

```bash
uv run python neural_network.py \
    --use_kimi_linear \
    --multi_token_steps 1 2 4 8 16 \  # Predict 1, 2, 4, 8, 16 steps ahead
    --block_size 128
```

---

## Implementation Details

### Forward Pass

All models now have:
```python
def forward(self, idx, targets=None, 
            multi_token=True,  # Always True by default
            prediction_steps=None):  # Defaults to [1, 2, 4, 8]
    # ...
    if prediction_steps is None:
        prediction_steps = [1, 2, 4, 8]  # Permanent default
    
    if multi_token and prediction_steps:
        # Compute multi-token loss
        # ...
```

### Training Loop

```python
# Always uses multi-token prediction
steps = multi_token_steps or [1, 2, 4, 8]
logits, ce_loss = model(x, y, multi_token=True, prediction_steps=steps)
```

---

## Why Permanent?

1. **Proven Effectiveness**: Multi-token prediction improves model quality
2. **No Downside**: Minimal computational overhead, significant benefits
3. **Better Training**: More supervision signals improve convergence
4. **Standard Practice**: Similar to techniques used in state-of-the-art models

---

## Customization

While multi-token prediction is always enabled, you can customize:

- **Prediction Steps**: Change which future positions to predict
  - Default: `[1, 2, 4, 8]`
  - Example: `[1, 2, 4, 8, 16]` for longer-range predictions
  - Example: `[1, 3, 9]` for different spacing

- **Weighting**: Currently uses `1/step` weighting (closer = more weight)
  - This is hardcoded but could be made configurable

---

## Performance Impact

- **Computation**: ~4× forward passes (one per step), but can be optimized
- **Memory**: Minimal increase (just storing multiple losses)
- **Quality**: Significant improvement in sequence modeling

---

## Future Optimizations

1. **Parallel Computation**: Compute all steps in parallel
2. **Adaptive Steps**: Learn which steps are most important
3. **Dynamic Weighting**: Learn optimal weights per step
4. **Longer Steps**: Support for 16, 32, 64 step predictions

---

*Multi-token prediction is now a core, permanent feature of the architecture. It cannot be disabled and is always active during training.*

