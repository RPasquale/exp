# GRPO (Group Relative Policy Optimization) Explained

## Overview

GRPO is a policy gradient method that combines supervised learning (cross-entropy) with reinforcement learning on generated sequences. It's particularly useful for language models where you want to:

1. Train on ground-truth next tokens (supervised learning)
2. Also learn from your own generated outputs (reinforcement learning)
3. Improve generation quality through online learning

## How GRPO Works

### Basic Algorithm

For each training step:

1. **Cross-Entropy Loss (Standard Training)**
   - Predict next tokens from ground-truth sequences
   - Loss: `CE = -log P(token | context)`

2. **GRPO Loss (Reinforcement Learning)** - Runs every N steps
   - For each input sequence, generate **M candidate continuations**
   - Compute rewards for each candidate
   - Normalize rewards within each group (z-score): `A = (r - mean(r)) / std(r)`
   - Policy gradient: `L_policy = -E[A * log π(a|s)]`
   - KL regularization: `L_kl = β * KL(π_θ || π_ref)` (prevents drift from reference)

3. **Combined Loss**
   - `L_total = (1 - α) * L_CE + α * (L_policy + L_kl)`
   - Where `α` is the GRPO weight (e.g., 0.3 = 30% GRPO, 70% CE)

### Key Components

#### 1. Group-Relative Advantages

Instead of using absolute rewards (which need baselines), GRPO normalizes rewards **within each group** of M candidates for the same input:

```
For input s:
  Generate M candidates: a₁, a₂, ..., aₘ
  Compute rewards: r₁, r₂, ..., rₘ
  Normalize: Aᵢ = (rᵢ - mean(r)) / std(r)
```

This makes advantages zero-centered and scale-invariant - no baseline needed!

#### 2. Reference Policy

The reference policy `π_ref` is a frozen copy of the model at initialization (or periodically updated checkpoint). The KL term `KL(π_θ || π_ref)` prevents the policy from deviating too far from the reference, stabilizing training.

#### 3. Online Updates

Unlike offline RL, GRPO generates candidates **during training** and updates immediately. This enables:
- Real-time learning from model's own outputs
- Adaptation to generation quality as model improves
- No need for separate dataset of generated samples

### Comparison to Other Methods

| Method | Baseline Needed | Offline/Online | Pros |
|--------|----------------|----------------|------|
| REINFORCE | Yes | Online | Simple |
| PPO | Yes | Online | Stable |
| GRPO | **No** | Online | Group normalization |
| DPO | No | Offline | Preference-based |

### In This Implementation

The `GRPOTrainerLM` class:

1. Takes input sequences `[B, T_in]`
2. Generates `M` continuations per input (autoregressive)
3. Computes rewards (currently using model's own probability as proxy)
4. Applies group-normalized advantages
5. Updates policy via gradient ascent on weighted log-probs

The reward function is currently a placeholder - in practice, you'd use:
- A separate reward model (trained on human preferences)
- Task-specific metrics (BLEU, ROUGE, etc.)
- Human ratings
- Multi-objective rewards

## Usage in Training

```python
# Enable GRPO training
python neural_network.py \
    --use_grpo \
    --grpo_weight 0.3 \      # 30% GRPO, 70% CE
    --grpo_interval 5 \      # GRPO update every 5 steps
    --grpo_M 4 \             # 4 candidates per input
    --grpo_beta_kl 0.05      # KL penalty strength
```

## Benefits

1. **No baseline estimator needed** - group normalization handles this
2. **Stable training** - KL regularization prevents collapse
3. **Online learning** - learns from generated outputs in real-time
4. **Combines SL + RL** - best of both worlds
5. **Scalable** - can generate M candidates in parallel

## Future Improvements

- Better reward functions (reward models, task metrics)
- Async reward computation (compute rewards while generating)
- Adaptive M (more candidates early, fewer later)
- Reference policy updates (periodic snapshots)

