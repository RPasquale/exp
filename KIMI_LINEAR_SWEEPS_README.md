# Kimi Linear Architecture: Hyperparameter Optimization via Bayesian Optimization and Monte Carlo Tree Search

## Abstract

This document provides a comprehensive mathematical and algorithmic description of the Kimi Linear attention architecture and its hyperparameter optimization framework. We implement three search strategies—Bayesian Optimization (BO), Monte Carlo Tree Search (MCTS), and a hybrid BO+MCTS approach—to optimize the hybrid linear-quadratic attention ratio (KDA:MLA) and continuous hyperparameters. The architecture employs Group Relative Policy Optimization (GRPO) for training, combining supervised learning with reinforcement learning on generated sequences.

---

## Table of Contents

1. [Kimi Linear Architecture](#1-kimi-linear-architecture)
2. [Mathematical Formulation](#2-mathematical-formulation)
3. [Hybrid Architecture](#3-hybrid-architecture)
4. [Training Methodology](#4-training-methodology)
5. [Hyperparameter Optimization](#5-hyperparameter-optimization)
6. [Implementation Details](#6-implementation-details)
7. [Usage](#7-usage)

---

## 1. Kimi Linear Architecture

### 1.1 Overview

Kimi Linear is an efficient attention mechanism that achieves **linear complexity** $O(Td^2)$ in sequence length $T$, compared to standard attention's quadratic $O(T^2d)$ complexity. The core innovation is the **Kimi Delta Attention (KDA)** mechanism, which maintains an associative memory state matrix that updates incrementally via a delta rule.

### 1.2 Architecture Components

The architecture consists of:
- **KimiDeltaAttention**: Core linear attention module with per-channel gating
- **HybridKimiLinearBlock**: Transformer block that can use either KDA or full attention (MLA)
- **KimiLinearTransformer**: Full transformer with configurable KDA:MLA ratio

---

## 2. Mathematical Formulation

### 2.1 Kimi Delta Attention (KDA)

The KDA mechanism maintains a state matrix $S_t \in \mathbb{R}^{D \times D}$ that evolves according to the following recurrence:

#### Core Update Equation

$$S_t = (I - \beta_t k_t k_t^T) \text{Diag}(\alpha_t) S_{t-1} + \beta_t k_t v_t^T$$

where:
- $S_t$: Associative memory state matrix at timestep $t$ (one per head)
- $k_t, v_t \in \mathbb{R}^D$: Key and value vectors at timestep $t$
- $\alpha_t \in [0,1]^D$: **Per-channel decay gate** (fine-grained forgetting per dimension)
- $\beta_t \in [0,1]$: **Learning rate gate** (delta rule update strength, per-head)
- $I$: Identity matrix

#### Output Computation

The output at timestep $t$ is:

$$o_t = S_t^T q_t$$

where $q_t \in \mathbb{R}^D$ is the query vector.

#### Implementation

The core KDA update is implemented in `KimiDeltaAttention.forward()`:

```118:135:experiments/attn_tinyshakespeare/kimi_linear.py
                # KDA update: S_t = (I - β_t k_t k_t^T) Diag(α_t) S_{t-1} + β_t k_t v_t^T
                # Step 1: Diag(α_t) S_{t-1}
                alpha_diag = torch.diag_embed(alpha_t)  # [B, D, D]
                S_decayed = torch.bmm(alpha_diag, S)  # [B, D, D]
                
                # Step 2: (I - β_t k_t k_t^T) applied to decayed state
                I = torch.eye(self.head_dim, device=x.device, dtype=x.dtype).unsqueeze(0)  # [1, D, D]
                k_outer = torch.bmm(k_t.unsqueeze(2), k_t.unsqueeze(1))  # [B, D, D]
                update_matrix = I - beta_t.unsqueeze(-1) * k_outer  # [B, D, D]
                S = torch.bmm(update_matrix, S_decayed)
                
                # Step 3: Add delta update: + β_t k_t v_t^T
                kv_update = beta_t.unsqueeze(-1) * torch.bmm(k_t.unsqueeze(2), v_t.unsqueeze(1))  # [B, D, D]
                S = S + kv_update
                
                # Step 4: Compute output: o_t = S_t^T q_t
                o_t = torch.bmm(q_t.unsqueeze(1), S.transpose(1, 2)).squeeze(1)  # [B, D]
                head_outputs.append(o_t)
```

### 2.2 Gate Computation

The gates $\alpha_t$ and $\beta_t$ are computed via learned projections:

#### Per-Channel Decay Gate

$$\alpha_t = \sigma(W_\alpha x_t + b_\alpha)$$

where $\sigma$ is the sigmoid function, ensuring $\alpha_t \in [0,1]^D$.

#### Per-Head Learning Rate Gate

$$\beta_t = \sigma(W_\beta x_t + b_\beta)$$

where $\beta_t \in [0,1]^H$ (one scalar per head).

#### Implementation

```85:92:experiments/attn_tinyshakespeare/kimi_linear.py
        # Compute gates
        # α: per-channel decay [B, T, C] -> [B, T, C] -> [B, H, T, D]
        alpha = self.alpha_gate(x)  # [B, T, C]
        alpha = alpha.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, T, D]
        
        # β: per-head learning rate [B, T] -> [B, H, T, 1]
        beta = self.beta_gate(x)  # [B, T, H]
        beta = beta.transpose(1, 2).unsqueeze(-1)  # [B, H, T, 1]
```

### 2.3 Complexity Analysis

- **Time Complexity**: $O(Td^2)$ per head (linear in sequence length $T$)
- **Space Complexity**: $O(d^2)$ per head (constant state matrix size)
- **Standard Attention**: $O(T^2d)$ time, $O(T^2)$ space

The linear complexity comes from the sequential update: each timestep requires only $O(d^2)$ operations to update $S_t$, independent of sequence length.

---

## 3. Hybrid Architecture

### 3.1 KDA:MLA Ratio

The hybrid architecture alternates between KDA layers and full Multi-Head Attention (MLA) layers:

- **KDA layers**: Linear complexity, efficient for long sequences
- **MLA layers**: Quadratic complexity, provides global connectivity

The ratio $\rho$ specifies how many KDA layers precede each MLA layer:
- $\rho = 3$: Pattern `KDA → KDA → KDA → MLA → ...`
- $\rho = 1$: Pattern `KDA → MLA → ...`

### 3.2 Implementation

```258:265:experiments/attn_tinyshakespeare/kimi_linear.py
        # Build hybrid blocks: 3 KDA : 1 MLA pattern
        self.blocks = nn.ModuleList()
        for i in range(depth):
            # Every (kda_ratio + 1)th block is full attention, others are KDA
            use_kda = (i % (kda_ratio + 1)) != kda_ratio
            self.blocks.append(
                HybridKimiLinearBlock(embed_dim, num_heads, mlp_ratio=4.0, dropout=dropout, use_kda=use_kda)
            )
```

---

## 4. Training Methodology

### 4.1 Multi-Token Prediction

Instead of predicting only the next token, the model predicts tokens at multiple future positions with steps $\{1, 2, 4, 8\}$:

**Loss Function**:

$$\mathcal{L}_{\text{CE}} = \sum_{s \in \{1,2,4,8\}} w_s \cdot \text{CE}(\text{logits}_{:, :T-s+1}, \text{targets}_{:, s-1:s-1+T-s+1})$$

where $w_s = \frac{1/s}{\sum_{s'} 1/s'}$ weights closer predictions more heavily.

**Implementation**:

```306:328:experiments/attn_tinyshakespeare/kimi_linear.py
            if multi_token and prediction_steps:
                # Multi-token prediction: predict tokens at multiple future positions
                losses = []
                for step in prediction_steps:
                    if step < T:
                        end_pos = T - step + 1
                        if end_pos > 0:
                            pred_logits = logits[:, :end_pos, :]  # [B, end_pos, V]
                            pred_targets = targets[:, step-1:step-1+end_pos]  # [B, end_pos]
                            if pred_logits.size(1) > 0 and pred_targets.size(1) == pred_logits.size(1):
                                step_loss = F.cross_entropy(
                                    pred_logits.reshape(-1, pred_logits.size(-1)),
                                    pred_targets.reshape(-1)
                                )
                                losses.append(step_loss)
                if losses:
                    weights = [1.0 / step for step in prediction_steps if step < T and T - step + 1 > 0]
                    if len(weights) == len(losses) and len(weights) > 0:
                        weights = torch.tensor(weights, device=idx.device, dtype=torch.float32)
                        weights = weights / weights.sum()
                        loss = sum(w * l for w, l in zip(weights, losses))
```

### 4.2 Group Relative Policy Optimization (GRPO)

GRPO combines supervised learning with reinforcement learning on generated sequences.

#### 4.2.1 Algorithm

For each training step:

1. **Generate Candidates**: For each input sequence $s$, generate $M$ candidate continuations $\{a_1, \ldots, a_M\}$ using the current policy $\pi_\theta$.

2. **Compute Rewards**: Evaluate each candidate with reward function $r(s, a_i)$.

3. **Group-Normalized Advantages**: Compute advantages within each group:
   $$\mu_s = \frac{1}{M} \sum_{i=1}^M r(s, a_i)$$
   $$\sigma_s = \sqrt{\frac{1}{M} \sum_{i=1}^M (r(s, a_i) - \mu_s)^2}$$
   $$A_i = \frac{r(s, a_i) - \mu_s}{\sigma_s}$$

4. **Policy Loss**: 
   $$\mathcal{L}_{\text{policy}} = -\mathbb{E}_{s \sim \mathcal{D}} \left[ \frac{1}{M} \sum_{i=1}^M A_i \cdot \log \pi_\theta(a_i | s) \right]$$

5. **KL Regularization**:
   $$\mathcal{L}_{\text{KL}} = \beta \cdot \mathbb{E}_{s \sim \mathcal{D}} \left[ \text{KL}(\pi_\theta(\cdot | s) \| \pi_{\text{ref}}(\cdot | s)) \right]$$

6. **Total GRPO Loss**:
   $$\mathcal{L}_{\text{GRPO}} = \mathcal{L}_{\text{policy}} + \mathcal{L}_{\text{KL}}$$

7. **Combined Training Loss**:
   $$\mathcal{L}_{\text{total}} = (1 - \alpha) \cdot \mathcal{L}_{\text{CE}} + \alpha \cdot \mathcal{L}_{\text{GRPO}}$$

where $\alpha \in [0,1]$ is the GRPO weight (typically 0.3).

#### 4.2.2 Implementation

The group-normalized advantages are computed as:

```387:391:experiments/attn_tinyshakespeare/grpo_trainer.py
        # Group-normalized advantages (z-score per input)
        mu = rewards.mean(dim=1, keepdim=True)  # [B, 1]
        sd = rewards.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-8)  # [B, 1]
        A = (rewards - mu) / sd  # [B, M]
        A = A.detach()  # Advantage is a weight, no gradient
```

The GRPO loss is computed as:

```397:401:experiments/attn_tinyshakespeare/grpo_trainer.py
        # GRPO objective:
        #   L = -E[A * log π(a|s)] + beta * KL(π_θ || π_ref)
        kl_est = (total_logp_cur - total_logp_ref).mean()
        policy_term = -(A * total_logp_cur).mean()
        grpo_loss = policy_term + self.cfg.beta_kl * kl_est
```

#### 4.2.3 Reward Functions

The framework supports multiple reward metrics:

- **Perplexity**: $r = -\exp(\text{CE}(\text{generated}))$
- **Diversity**: $r = |\text{unique tokens}| / \text{length}$
- **Length**: $r = \text{length}$ (normalized)

Multiple metrics can be combined, with rewards computed on the same generated candidates to avoid redundant generation.

---

## 5. Hyperparameter Optimization

We implement three search strategies to optimize:
- **Discrete**: KDA:MLA ratio $\rho \in \{1, 2, 3, 4, 5, 6\}$
- **Continuous**: Learning rate $lr$, dropout, batch size, block size, embed dim, depth, num heads

### 5.1 Bayesian Optimization (BO)

#### 5.1.1 Gaussian Process Model

BO uses a Gaussian Process (GP) to model the objective function $f: \mathcal{X} \to \mathbb{R}$:

$$f(\mathbf{x}) \sim \mathcal{GP}(\mu(\mathbf{x}), k(\mathbf{x}, \mathbf{x}'))$$

where $k$ is the kernel function. We use an **Automatic Relevance Determination (ARD) RBF kernel**:

$$k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp\left(-\frac{1}{2} \sum_{i=1}^d \frac{(x_i - x'_i)^2}{\ell_i^2}\right)$$

where:
- $\sigma_f^2$: Signal variance
- $\ell_i$: Length scale for dimension $i$ (learned)

#### 5.1.2 Posterior Distribution

Given observations $(\mathbf{X}, \mathbf{y})$, the posterior at a new point $\mathbf{x}_*$ is:

$$\mu(\mathbf{x}_*) = \mathbf{k}_*^T (\mathbf{K} + \sigma_n^2 I)^{-1} \mathbf{y}$$
$$\sigma^2(\mathbf{x}_*) = k(\mathbf{x}_*, \mathbf{x}_*) - \mathbf{k}_*^T (\mathbf{K} + \sigma_n^2 I)^{-1} \mathbf{k}_*$$

where:
- $\mathbf{K}_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)$: Kernel matrix
- $\mathbf{k}_* = [k(\mathbf{x}_*, \mathbf{x}_1), \ldots, k(\mathbf{x}_*, \mathbf{x}_N)]^T$
- $\sigma_n^2$: Observation noise variance

#### 5.1.3 Acquisition Function: Expected Improvement

The **Expected Improvement (EI)** acquisition function is:

$$\text{EI}(\mathbf{x}) = \begin{cases}
(\mu(\mathbf{x}) - f_{\text{best}}) \Phi(z) + \sigma(\mathbf{x}) \phi(z) & \text{if } \sigma(\mathbf{x}) > 0 \\
0 & \text{if } \sigma(\mathbf{x}) = 0
\end{cases}$$

where:
- $z = \frac{f_{\text{best}} - \mu(\mathbf{x})}{\sigma(\mathbf{x})}$
- $\Phi, \phi$: CDF and PDF of standard normal distribution
- $f_{\text{best}}$: Best observed value

**Implementation**:

```75:79:experiments/attn_tinyshakespeare/bo.py
def ei(mu: Tensor, var: Tensor, best: float) -> Tensor:
    std = var.clamp_min(1e-12).sqrt()
    z = (best - mu) / std
    normal = torch.distributions.Normal(torch.tensor(0., device=mu.device), torch.tensor(1., device=mu.device))
    return (best - mu) * normal.cdf(z) + std * torch.exp(normal.log_prob(z))
```

#### 5.1.4 Algorithm

**Algorithm 1: Bayesian Optimization Sweep**

```
1. Initialize: X ← random samples, y ← evaluate f(X)
2. Fit GP on (X, y)
3. For iteration = 1 to n_iter:
   a. x_next ← argmax_{x} EI(x)  (optimize acquisition)
   b. y_next ← evaluate f(x_next)
   c. X ← [X; x_next], y ← [y; y_next]
   d. Fit GP on (X, y)
4. Return: argmin_{x ∈ X} y
```

**Implementation**:

```233:294:experiments/attn_tinyshakespeare/kimi_sweep.py
    # Phase 2: GP-guided acquisition
    print(f"\n[Kimi Sweep] Phase 2: GP-guided acquisition ({n_iter} iterations)")
    gp = TinyGP(dim=8).to(device)  # 8 dimensions
    
    for it in range(n_iter):
        print(f"\n[Kimi Sweep] Iteration {it+1}/{n_iter}")
        print(f"[Kimi Sweep] Fitting GP...")
        gp.fit(X, y, steps=120, lr=0.05)
        best = float(y.min().item())
        print(f"[Kimi Sweep] Current best: {best:.4f}")
        
        print(f"[Kimi Sweep] Optimizing acquisition function...")
        def acq_fun(U: torch.Tensor):
            mu, var = gp.posterior(U)
            return ei(mu, var, best)
        
        U_next = acq_opt(acq_fun, dim=8, starts=32, steps=100, lr=0.05, device=device)
        params = decode(U_next, space)
        print(f"[Kimi Sweep] Next candidate:")
        for k, v in params.items():
            print(f"  {k}={v}")
        
        run_name = f"kimi-gp-{it+1}-bs{params['batch_size']}-emb{params['embed_dim']}-d{params['depth']}"
        
        try:
            stats = train_run(
                output_dir=output_dir,
                block_size=params["block_size"],
                embed_dim=params["embed_dim"],
                depth=params["depth"],
                num_heads=params["num_heads"],
                batch_size=params["batch_size"],
                lr=params["lr"],
                dropout=params["dropout"],
                max_steps=max_steps,
                eval_interval=eval_interval,
                use_kimi_linear=True,
                kda_ratio=params["kda_ratio"],
                use_grpo=use_grpo,
                grpo_weight=grpo_weight,
                grpo_interval=grpo_interval,
                grpo_metrics=grpo_metrics,
                grpo_generation_length=min(16, params["block_size"] // 8),  # Conservative
                early_stopping_patience=early_stopping_patience,
                wandb_project=wandb_project,
                wandb_run_name=run_name,
                wandb_config={"sweep_trial": n_init + it + 1, "sweep_phase": "gp"},
                use_subword_tokenization=use_subword_tokenization,
                subword_model=subword_model,
            )
            score = stats["best_val"]
            X = torch.cat([X, encode(params, space).unsqueeze(0)], dim=0)
            y = torch.cat([y, torch.tensor([score], device=device)], dim=0)
            print(f"[Kimi Sweep] Iteration {it+1} result: val_loss={score:.4f}")
            if score < best_so_far:
                best_so_far = score
                print(f"[Kimi Sweep] New best found! val_loss={best_so_far:.4f}")
        except Exception as e:
            print(f"[Kimi Sweep] Iteration {it+1} failed: {e}")
            # High penalty for failed trials
            X = torch.cat([X, encode(params, space).unsqueeze(0)], dim=0)
            y = torch.cat([y, torch.tensor([100.0], device=device)], dim=0)
```

### 5.2 Monte Carlo Tree Search (MCTS)

MCTS explores the discrete KDA:MLA ratio space using a tree structure.

#### 5.2.1 Upper Confidence Bound (UCB)

MCTS uses **UCB1** for node selection:

$$\text{UCB}(v) = -\bar{V}(v) + c \sqrt{\frac{\ln N(p(v))}{N(v)}}$$

where:
- $v$: Current node
- $\bar{V}(v)$: Mean value (validation loss, lower is better)
- $N(v)$: Visit count
- $p(v)$: Parent node
- $c$: Exploration constant (typically $\sqrt{2}$)

Since lower is better, we use $-\bar{V}(v)$ for exploitation.

**Implementation**:

```36:48:experiments/attn_tinyshakespeare/kimi_mcts_sweep.py
    def ucb_value(self, exploration_weight: float = 1.414) -> float:
        """Upper Confidence Bound for selection."""
        if self.visits == 0:
            return float('inf')
        if self.parent is None:
            return -self.mean_value  # Lower loss is better
        exploitation = -self.mean_value  # Negative because lower is better
        exploration = exploration_weight * math.sqrt(
            math.log(self.parent.visits) / self.visits
        )
        return exploitation + exploration
```

#### 5.2.2 Algorithm

**Algorithm 2: Monte Carlo Tree Search**

```
1. Initialize: root node with base config
2. For iteration = 1 to n_iter:
   a. SELECT: Traverse tree using UCB to leaf
   b. EXPAND: Generate child nodes (vary kda_ratio)
   c. ROLLOUT: Evaluate configuration (train model)
   d. BACKPROPAGATE: Update node statistics up tree
3. Return: best configuration found
```

**Implementation**:

```212:241:experiments/attn_tinyshakespeare/kimi_mcts_sweep.py
        for iteration in range(n_iterations):
            print(f"\n[MCTS] Iteration {iteration+1}/{n_iterations}")
            
            # Selection: traverse to leaf
            leaf = self._select(self.root, depth=0)
            
            # Expansion: add children if not already expanded
            if leaf.visits == 0 or not leaf.children:
                children = self._expand_node(leaf)
                if children:
                    leaf = random.choice(children)  # Random child for rollout
                # If no children, use leaf itself
            
            # Rollout: evaluate configuration
            run_name = f"mcts-iter{iteration+1}-kda{leaf.config.get('kda_ratio', 3)}"
            value = self._rollout(
                leaf, output_dir, max_steps, eval_interval,
                use_grpo, grpo_weight, grpo_interval, grpo_metrics,
                early_stopping_patience, wandb_project, run_name,
                use_subword_tokenization, subword_model
            )
            
            # Backpropagation
            self._backpropagate(leaf, value)
            
            # Track best
            if value < best_overall:
                best_overall = value
                best_config = leaf.config.copy()
                print(f"[MCTS] New best! val_loss={best_overall:.4f}, kda_ratio={best_config.get('kda_ratio', 3)}")
```

### 5.3 Hybrid BO+MCTS Search

The hybrid approach combines MCTS for discrete ratio selection with BO for continuous hyperparameter optimization.

#### 5.3.1 Strategy

- **MCTS**: Selects which KDA:MLA ratio $\rho$ to explore
- **BO**: Optimizes continuous hyperparameters for the selected ratio
- **Separate GP models**: Each ratio gets its own GP that learns ratio-specific patterns

#### 5.3.2 Algorithm

**Algorithm 3: Hybrid BO+MCTS Search**

```
1. Initialize:
   - Create MCTS tree: root → one node per kda_ratio
   - Create GP model per kda_ratio
   - Initialize BO data per ratio (random trials)

2. Phase 1 - Initialization:
   For each kda_ratio:
     For init = 1 to bo_init_per_ratio:
       a. Sample random hyperparameters
       b. Evaluate configuration
       c. Update GP and MCTS node

3. Phase 2 - Hybrid Search:
   For iteration = 1 to n_iter:
     a. MCTS: Select kda_ratio using UCB
     b. BO: Optimize hyperparameters for selected ratio
     c. Evaluate configuration
     d. Update GP and MCTS node statistics
```

**Implementation**:

```326:361:experiments/attn_tinyshakespeare/kimi_hybrid_sweep.py
        for iteration in range(n_iterations):
            print(f"\n[Hybrid] Iteration {iteration+1}/{n_iterations}")
            
            # 1. MCTS selects which KDA ratio to explore
            selected_node = self._select_kda_ratio()
            kda_ratio = selected_node.kda_ratio
            print(f"[Hybrid] MCTS selected: kda_ratio={kda_ratio}:1 (visits={selected_node.visits}, best={selected_node.best_value:.4f})")
            
            # 2. BO optimizes hyperparameters for this ratio
            params = self._bo_optimize_for_ratio(kda_ratio, device)
            run_name = f"hybrid-iter{iteration+1}-kda{kda_ratio}"
            
            # 3. Evaluate configuration
            loss = self._evaluate_config(
                params, output_dir, max_steps, eval_interval,
                use_grpo, grpo_weight, grpo_interval, grpo_metrics,
                early_stopping_patience, wandb_project, run_name,
                use_subword_tokenization, subword_model
            )
            
            # 4. Update BO data
            X_cont = self._encode_continuous(params).unsqueeze(0)
            X_old, y_old = self.bo_data[kda_ratio]
            self.bo_data[kda_ratio] = (
                torch.cat([X_old, X_cont], dim=0),
                torch.cat([y_old, torch.tensor([loss], device=device)])
            )
            
            # 5. Update MCTS node
            self._backpropagate(selected_node, loss)
            
            # Track best
            if loss < best_overall:
                best_overall = loss
                best_config = params.copy()
                print(f"[Hybrid] New best! kda_ratio={kda_ratio}, loss={loss:.4f}")
```

#### 5.3.3 Continuous Parameter Encoding

Continuous hyperparameters are encoded to $[0,1]$ for GP modeling:

- **Learning rate** (log scale): $u_0 = \frac{\ln(lr) - \ln(lr_{\min})}{\ln(lr_{\max}) - \ln(lr_{\min})}$
- **Dropout**: $u_1 = \frac{dropout - dropout_{\min}}{dropout_{\max} - dropout_{\min}}$
- **Discrete choices** (batch, block, embed, depth, heads): Linear mapping to $[0,1]$

**Implementation**:

```45:78:experiments/attn_tinyshakespeare/kimi_sweep.py
def encode(params: Dict, space: KimiSweepSpace) -> torch.Tensor:
    """Encode hyperparameters to [0,1] normalized space."""
    lr = params["lr"]
    dropout = params["dropout"]
    
    # Log scale for LR
    u0 = (torch.log(torch.tensor(lr)) - torch.log(torch.tensor(space.lr_low))) / (
        torch.log(torch.tensor(space.lr_high)) - torch.log(torch.tensor(space.lr_low))
    )
    u1 = (dropout - space.dropout_low) / (space.dropout_high - space.dropout_low)
    
    # KDA ratio - key parameter for hybrid search
    kda_ratio = params["kda_ratio"]
    kda_idx = space.kda_ratio_options.index(kda_ratio)
    u2 = kda_idx / (len(space.kda_ratio_options) - 1) if len(space.kda_ratio_options) > 1 else 0.0
    
    # Normalize discrete choices (simple linear mapping)
    batch_idx = space.batch_size_options.index(params["batch_size"])
    u3 = batch_idx / (len(space.batch_size_options) - 1) if len(space.batch_size_options) > 1 else 0.0
    
    block_idx = space.block_size_options.index(params["block_size"])
    u4 = block_idx / (len(space.block_size_options) - 1) if len(space.block_size_options) > 1 else 0.0
    
    embed_idx = space.embed_dim_options.index(params["embed_dim"])
    u5 = embed_idx / (len(space.embed_dim_options) - 1) if len(space.embed_dim_options) > 1 else 0.0
    
    depth_idx = space.depth_options.index(params["depth"])
    u6 = depth_idx / (len(space.depth_options) - 1) if len(space.depth_options) > 1 else 0.0
    
    heads_idx = space.heads_options.index(params["num_heads"])
    u7 = heads_idx / (len(space.heads_options) - 1) if len(space.heads_options) > 1 else 0.0
    
    return torch.tensor([float(u0), float(u1), float(u2), float(u3), float(u4), float(u5), float(u6), float(u7)],
                       device=torch.device("cuda" if torch.cuda.is_available() else "cpu"), dtype=torch.float32)
```

---

## 6. Implementation Details

### 6.1 Memory Optimization

KDA maintains state matrices $S_t \in \mathbb{R}^{B \times D \times D}$ per head. To reduce memory usage:

1. **Periodic cache clearing**: Clear GPU cache every 32 timesteps
2. **State deletion**: Delete state matrices after each head
3. **CPU offloading**: Move generated sequences to CPU immediately

```137:153:experiments/attn_tinyshakespeare/kimi_linear.py
                # MEMORY OPTIMIZATION: Periodically clear intermediate tensors for long sequences
                if t % 32 == 0 and t > 0:
                    if hasattr(torch, 'mps') and torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                    elif torch.cuda.is_available():
                        torch.cuda.empty_cache()
            
            # Stack outputs for this head: [B, T, D]
            head_output = torch.stack(head_outputs, dim=1)
            outputs.append(head_output)
            
            # Clear state after each head to free memory
            del S
            if hasattr(torch, 'mps') and torch.backends.mps.is_available():
                torch.mps.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
```

### 6.2 Early Stopping

Training stops early if validation loss doesn't improve for `patience` evaluations:

```python
if val_loss < best_val - min_delta:
    best_val = val_loss
    steps_since_improvement = 0
    # Save checkpoint
else:
    steps_since_improvement += 1
    if steps_since_improvement >= patience:
        break  # Early stopping
```

### 6.3 Tokenization Modes

#### Character-Level
- Vocabulary size: 65 (ASCII characters)
- Simple character-to-index mapping

#### Subword (BPE)
- Vocabulary size: 50,257 (GPT-2) or 100,256 (cl100k_base)
- Uses `tiktoken` for BPE tokenization

Both tokenization modes can be searched in parallel to compare performance.

---

## 7. Usage

### 7.1 Bayesian Optimization Sweep

```bash
python run_kimi_sweep.py \
    --wandb_project kimi-bo-sweep \
    --n_init 8 \
    --n_iter 20 \
    --max_steps 10000 \
    --use_subword  # Optional: use subword tokenization
```

### 7.2 MCTS Sweep

```bash
python run_kimi_mcts_sweep.py \
    --wandb_project kimi-mcts-sweep \
    --n_iterations 50 \
    --kda_ratios 1 2 3 4 5 6 \
    --max_steps 10000
```

### 7.3 Hybrid BO+MCTS Sweep

```bash
python run_kimi_hybrid_sweep.py \
    --wandb_project kimi-hybrid-sweep \
    --n_iterations 50 \
    --kda_ratios 1 2 3 4 5 6 \
    --bo_init_per_ratio 3 \
    --max_steps 10000
```

### 7.4 Full Sweep (Both Tokenizations)

```bash
python run_full_hybrid_sweep.py \
    --wandb_project kimi-full-sweep \
    --n_iterations 50 \
    --kda_ratios 1 2 3 4 5 6 \
    --max_steps 10000 \
    --subword_model gpt2
```

This runs hybrid searches for both character-level and subword tokenization, allowing comparison of optimal KDA:MLA ratios across tokenization modes.

---

## References

1. MoonshotAI (2025). *Kimi Linear: An Expressive, Efficient Attention Architecture*
2. Rasmussen, C. E., & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*
3. Browne, C. et al. (2012). *A Survey of Monte Carlo Tree Search Methods*
4. Kocsis, L., & Szepesvári, C. (2006). *Bandit Based Monte-Carlo Planning*

---

## Appendix: Notation

| Symbol | Description |
|--------|-------------|
| $T$ | Sequence length |
| $D$ | Embedding dimension per head |
| $H$ | Number of attention heads |
| $S_t$ | State matrix at timestep $t$ |
| $\alpha_t$ | Per-channel decay gate |
| $\beta_t$ | Learning rate gate |
| $k_t, v_t, q_t$ | Key, value, query vectors |
| $\rho$ | KDA:MLA ratio |
| $M$ | Number of GRPO candidates |
| $\mathcal{L}_{\text{CE}}$ | Cross-entropy loss |
| $\mathcal{L}_{\text{GRPO}}$ | GRPO loss |
| $\alpha$ | GRPO weight |
| $\beta$ | KL penalty weight |

---

*Document Version: 1.0*  
*Last Updated: 2025*

