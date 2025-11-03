# Multi-Token Prediction + GRPO Training

## Overview

This training setup combines:
1. **Multi-token prediction** for Cross-Entropy loss
2. **GRPO (Group Relative Policy Optimization)** on candidate generations
3. Both use the **same sequence length** for alignment

## How It Works

### 1. Multi-Token Prediction (CE Loss)

Instead of just predicting the next token, the model predicts tokens at multiple future positions:
- **Steps**: [1, 2, 4, 8] by default
- **Step=k**: At position `t`, predict token at position `t+k`
- **Weighted loss**: Closer predictions (step=1) weighted more than distant ones

**Benefits:**
- Learns better sequence representations
- Improves long-range dependencies
- More robust token predictions

**Example:**
```
Input:  [The, quick, brown, fox, jumps]
Target: [quick, brown, fox, jumps, over]

Step 1: Predict "quick" from "The", "brown" from "quick", etc.
Step 2: Predict "brown" from "The", "fox" from "quick", etc.
Step 4: Predict "fox" from "The", "over" from "quick", etc.
```

### 2. GRPO on Candidate Generations

After learning from ground truth (CE), the model generates candidate continuations and optimizes them for reward metrics:

- **Same sequence length**: GRPO generates continuations of length equal to input sequence
- **M candidates**: Generate M=4 different continuations per input
- **Reward metrics**: BLEU, ROUGE, perplexity, length, diversity, etc.
- **Group normalization**: Advantages are z-scored per input (no baseline needed)

### 3. Sequential and Complementary Training

**Training Flow:**
```
Step 1: CE Loss (Multi-token prediction on ground truth)
  ↓
Step 2: GRPO Loss (Reward optimization on generated candidates)
  ↓
Combined: total_loss = (1 - grpo_weight) * ce_loss + grpo_weight * grpo_loss
```

**Why Complementary:**
- **CE**: Learns from ground truth, teaches model what correct tokens are
- **GRPO**: Optimizes for task-specific metrics (quality, diversity, etc.)
- **Same sequences**: Both operate on sequences of equal length, ensuring alignment

**Why Sequential:**
- CE happens every step (learning from data)
- GRPO happens every `grpo_interval` steps (optimizing for rewards)
- Model learns correct patterns first (CE), then refines for metrics (GRPO)

## Configuration

```python
train_run(
    use_multi_token=True,           # Enable multi-token prediction
    multi_token_steps=[1, 2, 4, 8], # Prediction steps
    use_grpo=True,                   # Enable GRPO
    grpo_weight=0.3,                 # 30% GRPO, 70% CE
    grpo_interval=5,                 # GRPO every 5 steps
    grpo_group_M=4,                  # 4 candidates per input
    grpo_metrics=["perplexity", "diversity"],  # Optimize multiple rewards jointly
)
```

## Benefits

1. **Better Representations**: Multi-token prediction improves sequence understanding
2. **Task-Specific Optimization**: GRPO optimizes for metrics beyond just perplexity
3. **Aligned Training**: Same sequence lengths ensure consistent learning
4. **Robust Learning**: CE provides stability, GRPO provides task-specific refinement
