# Multi-Scale Kimi: Complete Isolated Implementation

**This is the BEST AND ALL ENHANCED FEATURES MODEL** - a complete, self-contained implementation of the Multi-Scale Kimi architecture with all improvements.

---

## 🚀 Features

### Core Architecture
- **Multi-Tokenization**: Trains simultaneously on character, subword, and word levels
- **Multi-Token Prediction**: Predicts tokens at multiple future positions (permanent feature)
- **Enhanced KDA**: Multi-scale state matrices, learned initialization, residual updates, adaptive gates
- **Enhanced MLA**: RoPE position embeddings, sparse attention patterns
- **Hybrid Architecture**: 3:1 KDA:MLA ratio (configurable)
- **GRPO Training**: Group Relative Policy Optimization with multiple reward metrics

---

## 📁 File Structure

```
multi-scale-kimi/
├── __init__.py              # Package initialization
├── enhanced_attention.py    # Enhanced KDA and MLA implementations
├── model.py                 # MultiTokenizationKimiTransformer
├── data.py                  # Data loading and multi-tokenization
├── train.py                 # Complete training script
├── grpo_trainer.py         # GRPO trainer for reinforcement learning
├── optim_utils.py          # Muon + AdamW optimizer setup
├── reward_metrics.py       # Reward functions (BLEU, ROUGE, perplexity, etc.)
├── main.py                 # CLI entry point
└── README.md               # This file
```

---

## 🎯 Quick Start

### Basic Training

```bash
cd experiments/attn_tinyshakespeare/multi-scale-kimi
uv run python main.py \
    --out ./output \
    --block_size 128 \
    --embed_dim 128 \
    --depth 4 \
    --heads 4 \
    --batch_size 16 \
    --max_steps 5000
```

### With GRPO

```bash
uv run python main.py \
    --out ./output \
    --use_grpo \
    --grpo_weight 0.3 \
    --grpo_interval 5 \
    --grpo_M 4 \
    --grpo_metrics perplexity diversity
```

### Full Configuration

```bash
uv run python main.py \
    --out ./output \
    --block_size 256 \
    --embed_dim 256 \
    --depth 6 \
    --heads 8 \
    --batch_size 32 \
    --lr 3e-4 \
    --max_steps 10000 \
    --eval_interval 100 \
    --early_stopping_patience 10 \
    --kda_ratio 3 \
    --kda_num_scales 2 \
    --mla_sparse_pattern local_global \
    --use_grpo \
    --grpo_weight 0.3 \
    --grpo_metrics perplexity diversity length \
    --wandb_project multi-scale-kimi \
    --wandb_run_name run-001
```

### Hybrid BO+MCTS Sweep

Run the hybrid Bayesian Optimization + Monte Carlo Tree Search sweep to find the optimal KDA:MLA ratio:

```bash
uv run python main.py \
    --sweep \
    --out ./sweep_output \
    --sweep_iterations 50 \
    --sweep_init_per_ratio 3 \
    --kda_ratio_options 1 2 3 4 5 6 \
    --max_steps 5000 \
    --use_grpo \
    --grpo_weight 0.3 \
    --grpo_metrics perplexity diversity \
    --wandb_project multi-scale-kimi-sweep
```

The sweep will:
1. **Initialize**: Run 3 random trials for each KDA ratio (1:1, 2:1, 3:1, 4:1, 5:1, 6:1)
2. **Search**: Use MCTS to select which ratio to explore, then BO to optimize hyperparameters for that ratio
3. **Learn**: Each ratio gets its own GP model that learns ratio-specific patterns
4. **Converge**: Focuses more exploration on promising ratios

---

## 🏗️ Architecture

### Multi-Tokenization

The model trains on **three tokenization levels simultaneously**:

1. **Character-level**: Fine-grained, learns spelling and morphology
2. **Subword-level**: Medium-grained, learns common phrases (BPE)
3. **Word-level**: Coarse-grained, learns semantic units

Each level:
- Has its own embedding layer
- Has its own output head
- Shares the same transformer blocks
- Contributes to the combined loss

### Multi-Token Prediction

**Always enabled** - predicts tokens at positions [1, 2, 4, 8] ahead:
- Forces the model to look ahead multiple steps
- Learns longer-range dependencies
- Improves sequence modeling

Applied **per tokenization level**, making each learn its distribution extra well.

### Enhanced KDA Features

- **Multi-scale state matrices**: Multiple state matrices with different decay rates
- **Learned state initialization**: `S_0` is a learnable parameter
- **Residual state updates**: Residual connections in state update
- **Adaptive gate mechanisms**: Context-aware `alpha` and `beta` gates

### Enhanced MLA Features

- **RoPE (Rotary Position Embeddings)**: Better relative position encoding
- **Sparse attention patterns**: Local+global, dilated, or block-sparse attention

---

## 📊 Training Process

### Loss Computation

For each tokenization level:
1. Forward pass through shared transformer blocks
2. Get logits from level-specific head
3. Compute multi-token prediction loss (steps [1, 2, 4, 8])
4. Weight by tokenization weight (default: char=0.4, subword=0.4, word=0.2)

Combined loss:
```
total_loss = 0.4 * char_loss + 0.4 * subword_loss + 0.2 * word_loss
```

### GRPO (Optional)

If enabled:
1. Generate M candidate continuations per input
2. Compute rewards for each candidate (perplexity, diversity, etc.)
3. Compute group-normalized advantages
4. Policy gradient update with KL regularization

---

## 🔧 Configuration Options

### Model Architecture

- `--block_size`: Context window size (default: 128)
- `--embed_dim`: Embedding dimension (default: 128)
- `--depth`: Number of transformer layers (default: 4)
- `--heads`: Number of attention heads (default: 4)
- `--dropout`: Dropout rate (default: 0.1)
- `--kda_ratio`: KDA:MLA ratio (default: 3, meaning 3 KDA layers per 1 MLA layer)

### Enhanced KDA

- `--kda_num_scales`: Number of multi-scale state matrices (default: 1)
- `--kda_use_learned_init`: Enable learned state initialization (default: True)
- `--kda_use_residual`: Enable residual state updates (default: True)
- `--kda_use_adaptive_gates`: Enable adaptive gates (default: False for memory)

### Enhanced MLA

- `--mla_use_rope`: Use RoPE position embeddings (default: True)
- `--mla_sparse_pattern`: Sparse pattern: `local_global`, `dilated`, `block_sparse`, or `none` (default: `local_global`)
- `--mla_local_window`: Local attention window size (default: 64)
- `--mla_global_stride`: Global attention stride (default: 8)

### Multi-Tokenization

- `--use_char_level`: Enable character-level (default: True)
- `--use_subword_level`: Enable subword-level (default: True)
- `--use_word_level`: Enable word-level (default: True)
- `--subword_model`: tiktoken model: `gpt2`, `cl100k_base`, or `p50k_base` (default: `gpt2`)

### Multi-Token Prediction

- `--multi_token_steps`: Prediction steps (default: [1, 2, 4, 8])
  - Always enabled, but you can customize which steps to use

### GRPO

- `--use_grpo`: Enable GRPO training
- `--grpo_weight`: Weight for GRPO loss (default: 0.3)
- `--grpo_interval`: Do GRPO update every N steps (default: 5)
- `--grpo_M`: Number of candidate generations per input (default: 4)
- `--grpo_beta_kl`: KL penalty weight (default: 0.05)
- `--grpo_metrics`: Reward metrics: `logprob`, `bleu`, `rouge`, `perplexity`, `length`, `diversity`, `distinct`

### Training

- `--batch_size`: Batch size (default: 16)
- `--lr`: Learning rate (default: 3e-4)
- `--max_steps`: Maximum training steps (default: 1000)
- `--eval_interval`: Evaluate every N steps (default: 100)
- `--early_stopping_patience`: Early stopping patience (default: None, disabled)

### Logging

- `--wandb_project`: WandB project name
- `--wandb_run_name`: WandB run name
- `--wandb_log_interval`: Log to WandB every N steps (default: 5 for live updates)

**Frequent Logging**: By default, metrics are logged to WandB every 5 steps, providing live-updating loss and reward curves. You'll see:
- `train/loss`: Total training loss
- `train/ce_loss`: Cross-entropy loss
- `train/ce_multi`: Multi-token prediction loss
- `train/ce_char`, `train/ce_subword`, `train/ce_word`: Per-tokenization-level losses
- `train/grpo_loss`: Total GRPO loss
- `train/grpo_loss_{metric}`: GRPO loss per metric (e.g., `grpo_loss_perplexity`)
- `train/grpo_reward_{metric}`: Reward per metric (e.g., `grpo_reward_perplexity`)
- `train/grpo_advantage_{metric}`: Advantage per metric
- `train/grpo_policy_loss_{metric}`: Policy loss per metric
- `train/grpo_kl_loss_{metric}`: KL loss per metric
- `val/loss`: Validation loss (logged at eval intervals)

---

## 📈 Expected Performance

### Memory Usage

| Configuration | VRAM Usage | Speed |
|--------------|------------|-------|
| Small (128/4/4) | ~2-4 GB | Fast |
| Medium (256/6/8) | ~8-12 GB | Medium |
| Large (512/12/16) | ~24-32 GB | Slow |

### Training Time

- Small model: ~1-2 hours for 5000 steps
- Medium model: ~4-6 hours for 5000 steps
- Large model: ~12-24 hours for 5000 steps

---

## 🎓 Key Concepts

### Multi-Tokenization

Each tokenization level trains on its own distribution:
- **Character**: `"hello"` → `['h', 'e', 'l', 'l', 'o']`
- **Subword**: `"hello"` → `['hello']`
- **Word**: `"hello world"` → `['hello', 'world']`

The model learns to handle all three simultaneously, creating richer representations.

### Multi-Token Prediction

Instead of just predicting the next token, the model predicts:
- Step 1: Next token (standard)
- Step 2: Token 2 positions ahead
- Step 4: Token 4 positions ahead
- Step 8: Token 8 positions ahead

This forces the model to learn longer-range dependencies.

### Enhanced KDA

The core KDA equation:
```
S_t = (I - β_t k_t k_t^T) Diag(α_t) S_{t-1} + β_t k_t v_t^T
```

With enhancements:
- **Multi-scale**: Multiple `S_t` matrices with different decay rates
- **Learned init**: `S_0` is learnable
- **Residual**: `S_t = λ * S_{t-1} + (1-λ) * S_updated`
- **Adaptive gates**: `α_t` and `β_t` depend on previous state

### Enhanced MLA

- **RoPE**: Rotates query/key embeddings based on position
- **Sparse patterns**: Reduces quadratic complexity
  - Local+global: Attend locally + every Nth token globally
  - Dilated: Attend with increasing dilation
  - Block-sparse: Attend within blocks

---

## 🔬 Advanced Usage

### Custom Tokenization Weights

You can adjust the loss weights for each tokenization level by modifying the model initialization:

```python
tokenization_weights = {
    'char': 0.5,      # 50% weight
    'subword': 0.3,   # 30% weight
    'word': 0.2       # 20% weight
}
```

### Custom Multi-Token Steps

```bash
--multi_token_steps 1 2 4 8 16  # Predict even further ahead
```

### Multiple GRPO Metrics

```bash
--grpo_metrics perplexity diversity length distinct
```

Each metric gets equal weight in the combined GRPO loss.

---

## 📝 Output Files

- `best.pt`: Best model checkpoint (saved when validation loss improves)
  - Contains: model state, tokenizer info, config, step, val_loss
- `data/tiny_shakespeare.txt`: Cached dataset

---

## 🐛 Troubleshooting

### Memory Issues

If you run out of memory:
1. Reduce `--batch_size` (try 8 or 4)
2. Reduce `--block_size` (try 64 or 32)
3. Reduce `--embed_dim` (try 64)
4. Reduce `--depth` (try 2 or 3)
5. Set `--kda_use_adaptive_gates` to False (already default)
6. Set `--kda_num_scales` to 1 (already default)

### Slow Training

- Reduce `--grpo_interval` (do GRPO less frequently)
- Reduce `--grpo_M` (fewer candidates)
- Disable GRPO if not needed

---

## 📚 References

- **Kimi Linear**: MoonshotAI, 2025
- **Multi-Token Prediction**: See `MULTI_TOKENIZATION_EXPLAINED.md`
- **GRPO**: Group Relative Policy Optimization
- **RoPE**: Rotary Position Embeddings (Su et al., 2021)

---

## 🎉 Summary

This is a **complete, isolated implementation** of the Multi-Scale Kimi architecture with:

✅ Multi-tokenization (char + subword + word)  
✅ Multi-token prediction (permanent)  
✅ Enhanced KDA (all improvements)  
✅ Enhanced MLA (RoPE + sparse attention)  
✅ GRPO training support  
✅ All optimized for memory efficiency  

**Everything you need is in this folder. No external dependencies on parent directories.**

---

*Multi-Scale Kimi: The best of all worlds, all in one place.*

