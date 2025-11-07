# Multi-Tokenization: Training on Multiple Distributions Simultaneously

## Core Concept

**Multi-tokenization trains the model on multiple tokenization levels (character, subword, word) simultaneously.** Each level represents a different distribution of the same underlying text, and the model learns to handle all of them at once.

---

## How It Works

### 1. **Separate Tokenization Levels**

The same text is tokenized three different ways:

- **Character-level**: `"hello"` → `['h', 'e', 'l', 'l', 'o']`
- **Subword-level**: `"hello"` → `['hello']` (or `['hel', 'lo']` if split)
- **Word-level**: `"hello world"` → `['hello', 'world']`

Each creates a **different distribution** of tokens with different:
- Vocabulary sizes (char: ~65, subword: ~50k, word: ~10k+)
- Sequence lengths (char: longest, word: shortest)
- Semantic granularity (char: finest, word: coarsest)

### 2. **Separate Embeddings, Shared Transformers**

```
Input Text
    ↓
┌─────────────────────────────────────┐
│  Multi-Tokenization                 │
├─────────────────────────────────────┤
│  Char:  ['h','e','l','l','o']      │
│  Subword: ['hello']                 │
│  Word:   ['hello']                  │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  Separate Embeddings               │
├─────────────────────────────────────┤
│  char_emb(char_tokens)              │
│  subword_emb(subword_tokens)        │
│  word_emb(word_tokens)              │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  SHARED Transformer Blocks          │
│  (Same weights for all levels)     │
├─────────────────────────────────────┤
│  Block 1: KDA/MLA                   │
│  Block 2: KDA/MLA                   │
│  ...                                 │
│  Block N: KDA/MLA                    │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  Separate Output Heads              │
├─────────────────────────────────────┤
│  char_head → char_vocab             │
│  subword_head → subword_vocab       │
│  word_head → word_vocab             │
└─────────────────────────────────────┘
```

### 3. **Training Process**

For each batch:

1. **Get batches for all levels**:
   ```python
   x_dict = {
       'char': [B, T_char],      # Character tokens
       'subword': [B, T_subword], # Subword tokens
       'word': [B, T_word]        # Word tokens
   }
   ```

2. **Process each level separately**:
   - Each level goes through its own embedding
   - All levels share the same transformer blocks
   - Each level gets its own output head

3. **Compute loss for each level**:
   - Character-level loss: `L_char = CE(char_logits, char_targets)`
   - Subword-level loss: `L_subword = CE(subword_logits, subword_targets)`
   - Word-level loss: `L_word = CE(word_logits, word_targets)`

4. **Combine losses**:
   ```python
   total_loss = w_char * L_char + w_subword * L_subword + w_word * L_word
   ```

5. **Backpropagate**:
   - Updates **shared transformer weights** based on all three losses
   - Updates **separate embedding/head weights** based on their respective losses

### 4. **Multi-Token Prediction Per Level**

**Multi-token prediction applies to EACH level separately**, making each learn its distribution extra well:

- **Character level**: Predicts chars at positions [1, 2, 4, 8] ahead
- **Subword level**: Predicts subwords at positions [1, 2, 4, 8] ahead
- **Word level**: Predicts words at positions [1, 2, 4, 8] ahead

This means:
- The model learns character-level patterns (fine-grained)
- The model learns subword-level patterns (medium-grained)
- The model learns word-level patterns (coarse-grained)
- **All simultaneously**, through shared weights

---

## Why This Works

### 1. **Multiple Distributions, Shared Representations**

The shared transformer blocks learn representations that work across all tokenization levels. This forces the model to:
- Capture patterns at multiple granularities
- Learn robust features that generalize
- Handle different sequence lengths and vocabularies

### 2. **Complementary Information**

Each tokenization level provides different information:
- **Character**: Fine-grained spelling, morphology
- **Subword**: Common phrases, compound words
- **Word**: Semantic units, high-level meaning

Training on all three simultaneously gives the model access to all this information.

### 3. **Regularization Effect**

Training on multiple distributions acts as a form of regularization:
- Prevents overfitting to any single tokenization scheme
- Forces the model to learn generalizable patterns
- Improves robustness to different input formats

### 4. **Multi-Token Prediction Amplifies Learning**

For each level, multi-token prediction:
- Forces the model to look ahead multiple steps
- Learns longer-range dependencies
- Improves sequence modeling for that distribution

When applied to all three levels, the model learns to predict ahead at:
- Character granularity (fine-grained future)
- Subword granularity (medium-grained future)
- Word granularity (coarse-grained future)

---

## Architecture Details

### Separate Components Per Level

```python
# Embeddings
self.char_emb = nn.Embedding(char_vocab_size, embed_dim)
self.subword_emb = nn.Embedding(subword_vocab_size, embed_dim)
self.word_emb = nn.Embedding(word_vocab_size, embed_dim)

# Position embeddings
self.char_pos_emb = nn.Parameter(...)
self.subword_pos_emb = nn.Parameter(...)
self.word_pos_emb = nn.Parameter(...)

# Output heads
self.char_head = nn.Linear(embed_dim, char_vocab_size)
self.subword_head = nn.Linear(embed_dim, subword_vocab_size)
self.word_head = nn.Linear(embed_dim, word_vocab_size)
```

### Shared Components

```python
# Shared transformer blocks (all levels use same weights)
self.blocks = nn.ModuleList([
    AdaptiveHybridKimiLinearBlock(...) for _ in range(depth)
])
self.ln_f = nn.LayerNorm(embed_dim)  # Shared layer norm
```

### Loss Combination

```python
# Default weights
tokenization_weights = {
    'char': 0.4,      # 40% weight
    'subword': 0.4,   # 40% weight
    'word': 0.2       # 20% weight
}

# Combined loss
total_loss = (
    0.4 * char_loss +
    0.4 * subword_loss +
    0.2 * word_loss
)
```

---

## Benefits

1. **Richer Representations**: Model learns patterns at multiple granularities
2. **Better Generalization**: Training on multiple distributions improves robustness
3. **Flexible Inference**: Can use any tokenization level at inference time
4. **Improved Sequence Modeling**: Multi-token prediction per level amplifies learning
5. **Complementary Learning**: Each level provides different information

---

## Training Flow

```
For each training step:
    1. Sample text batch
    2. Tokenize at all three levels → x_dict, y_dict
    3. Forward pass:
       - Embed each level separately
       - Process through shared transformer blocks
       - Get logits from separate heads
    4. Compute losses:
       - L_char = multi_token_CE(char_logits, char_targets)
       - L_subword = multi_token_CE(subword_logits, subword_targets)
       - L_word = multi_token_CE(word_logits, word_targets)
    5. Combine: L_total = w_char*L_char + w_subword*L_subword + w_word*L_word
    6. Backpropagate:
       - Updates shared transformer weights (from all losses)
       - Updates separate embedding/head weights (from their losses)
```

---

## Key Insight

**The model weights get trained multiple different times, in multiple different ways:**

- **Character distribution** trains the shared weights on fine-grained patterns
- **Subword distribution** trains the shared weights on medium-grained patterns
- **Word distribution** trains the shared weights on coarse-grained patterns

**Multi-token prediction makes the model learn each distribution extra well** by forcing it to predict multiple steps ahead at each granularity.

This creates a model that:
- Understands text at multiple levels of abstraction
- Generalizes well across different tokenization schemes
- Learns robust, multi-scale representations

---

*Multi-tokenization is a permanent feature that trains the model on multiple token distributions simultaneously, with multi-token prediction applied to each level for enhanced learning.*

