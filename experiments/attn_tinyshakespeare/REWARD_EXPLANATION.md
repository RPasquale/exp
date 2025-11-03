# Reward and GRPO Calculation Explanation

## Current Reward Calculation

**What's happening now:**
- The reward function receives `(input_ids, generated_ids)` pairs
- Currently using **log-probability** of generated tokens as reward
- Formula: `reward = mean(log P(token_i | context))` for all generated tokens
- This is a **negative value** (log-probs are negative), typically around -2 to -4

**Why you're seeing 0.015:**
- The old code was using `gen_probs.mean()` which averages over the entire vocabulary
- This always equals `1/V = 1/65 ≈ 0.015` regardless of quality
- This is a BUG - it's not actually measuring generation quality!

**Fixed reward:**
- Now uses actual log-probability: `log P(generated_token | context)`
- Gathers the log-prob of the actual generated token IDs
- This properly measures how confident the model is in its own generations
- Values will be negative (typically -2 to -4), higher (less negative) = better

## GRPO Calculation

**GRPO Loss Components:**

1. **Policy Term**: `L_policy = -E[A * log π(a|s)]`
   - `A` = group-normalized advantages (z-scored rewards per input)
   - `log π(a|s)` = log-probability of generated sequence under current policy
   - This encourages increasing probability of high-reward generations

2. **KL Term**: `L_kl = β * KL(π_θ || π_ref)`
   - Forward KL divergence between current and frozen reference policy
   - Prevents the policy from drifting too far from initialization
   - `β = 0.05` is the weight (typically small)

3. **Total GRPO Loss**: `L_grpo = L_policy + L_kl`

**Group-Normalized Advantages:**
- For each input, we generate M candidates
- Compute rewards: `[r_1, r_2, ..., r_M]`
- Normalize: `A_i = (r_i - mean(r)) / std(r)`
- This makes advantages zero-mean and scale-invariant
- No baseline estimator needed!

## What the Metrics Mean

**`grpo=0.0214`:**
- This is the total GRPO loss (policy_term + β*kl)
- Lower is better
- Decreasing over time means policy is improving

**`reward=0.015`:**
- This was the broken metric (always 1/V)
- Now fixed to use actual log-probabilities
- Should see negative values that increase (become less negative) as quality improves

## Integration with Task-Specific Metrics

The metrics in `reward_metrics.py` (BLEU, ROUGE, etc.) are now integrated:

- **BLEU/ROUGE**: Need reference sequences (would come from ground truth targets)
- **Perplexity**: Uses model's own probability (no reference needed)
- **Length**: Rewards appropriate generation length
- **Diversity**: Rewards token variety (avoids repetition)
- **Distinct-n**: Rewards unique n-grams

When you set `grpo_metrics=["bleu"]`, the training loop uses the BLEU reward function (it still needs reference continuations for full accuracy). You can mix metrics, e.g. `grpo_metrics=["perplexity", "diversity"]`, to update the policy on several rewards each GRPO step.
