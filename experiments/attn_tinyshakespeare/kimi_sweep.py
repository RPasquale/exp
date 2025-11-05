"""
Bayesian Optimization Sweep for Kimi Linear Architecture
Conservative memory settings to prevent OOM errors.
"""

from dataclasses import dataclass
from typing import Dict, Optional

import torch

from .bo import TinyGP, ei, acq_opt
from .train import train_run


@dataclass
class KimiSweepSpace:
    """Conservative search space for Kimi Linear hyperparameters."""
    # Learning rate (log scale)
    lr_low: float = 1e-4
    lr_high: float = 1e-3
    
    # Dropout
    dropout_low: float = 0.0
    dropout_high: float = 0.2
    
    # KDA:MLA ratio - the key hybrid parameter to search
    kda_ratio_options: tuple = (1, 2, 3, 4, 5, 6)  # 1:1 to 6:1 KDA:MLA
    
    # Batch size (discrete, conservative)
    batch_size_options: tuple = (8, 12, 16)
    
    # Block size (conservative for memory)
    block_size_options: tuple = (96, 128, 160)
    
    # Embed dim (conservative)
    embed_dim_options: tuple = (128, 160, 192)
    
    # Depth (conservative)
    depth_options: tuple = (4, 5, 6)
    
    # Heads (must divide embed_dim)
    heads_options: tuple = (4, 6, 8)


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


def decode(U: torch.Tensor, space: KimiSweepSpace) -> Dict:
    """Decode normalized space back to hyperparameters."""
    u0, u1, u2, u3, u4, u5, u6, u7 = [float(x) for x in U.tolist()]
    
    # LR (log scale)
    lr = float(torch.exp(torch.log(torch.tensor(space.lr_low)) + 
                         u0 * (torch.log(torch.tensor(space.lr_high)) - torch.log(torch.tensor(space.lr_low)))))
    
    # Dropout
    dropout = space.dropout_low + u1 * (space.dropout_high - space.dropout_low)
    
    # KDA ratio - key hybrid parameter
    kda_idx = int(round(u2 * (len(space.kda_ratio_options) - 1)))
    kda_ratio = space.kda_ratio_options[kda_idx]
    
    # Discrete choices
    batch_idx = int(round(u3 * (len(space.batch_size_options) - 1)))
    batch_size = space.batch_size_options[batch_idx]
    
    block_idx = int(round(u4 * (len(space.block_size_options) - 1)))
    block_size = space.block_size_options[block_idx]
    
    embed_idx = int(round(u5 * (len(space.embed_dim_options) - 1)))
    embed_dim = space.embed_dim_options[embed_idx]
    
    depth_idx = int(round(u6 * (len(space.depth_options) - 1)))
    depth = space.depth_options[depth_idx]
    
    heads_idx = int(round(u7 * (len(space.heads_options) - 1)))
    num_heads = space.heads_options[heads_idx]
    
    # Ensure heads divides embed_dim
    while embed_dim % num_heads != 0:
        if num_heads > embed_dim // 2:
            num_heads = embed_dim // 2
        else:
            num_heads += 1
    
    return {
        "lr": lr,
        "dropout": dropout,
        "kda_ratio": kda_ratio,
        "batch_size": batch_size,
        "block_size": block_size,
        "embed_dim": embed_dim,
        "depth": depth,
        "num_heads": num_heads,
    }


def run_kimi_sweep(
    output_dir: str,
    base_cfg: Optional[Dict] = None,
    n_init: int = 8,
    n_iter: int = 20,
    wandb_project: str = "kimi-linear-sweep",
    max_steps: int = 10000,
    eval_interval: int = 100,
    use_grpo: bool = True,
    grpo_weight: float = 0.3,
    grpo_interval: int = 30,
    grpo_metrics: Optional[list] = None,
    early_stopping_patience: int = 50,
    use_subword_tokenization: bool = False,
    subword_model: str = "gpt2",
):
    """
    Run Bayesian Optimization sweep for Kimi Linear architecture.
    
    Conservative memory settings to prevent OOM.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    space = KimiSweepSpace()
    
    if base_cfg is None:
        base_cfg = {}
    
    if grpo_metrics is None:
        grpo_metrics = ["perplexity", "diversity", "length"]
    
    print(f"\n{'='*60}")
    print(f"[Kimi Sweep] Starting Bayesian Optimization sweep")
    print(f"[Kimi Sweep] Initial random trials: {n_init}, GP-guided iterations: {n_iter}")
    print(f"[Kimi Sweep] Search space:")
    print(f"  - KDA:MLA ratio: {space.kda_ratio_options} (HYBRID KEY PARAMETER)")
    print(f"  - LR: [{space.lr_low:.2e}, {space.lr_high:.2e}] (log)")
    print(f"  - Dropout: [{space.dropout_low:.3f}, {space.dropout_high:.3f}]")
    print(f"  - Batch size: {space.batch_size_options}")
    print(f"  - Block size: {space.block_size_options}")
    print(f"  - Embed dim: {space.embed_dim_options}")
    print(f"  - Depth: {space.depth_options}")
    print(f"  - Heads: {space.heads_options}")
    print(f"[Kimi Sweep] WandB project: {wandb_project}")
    print(f"[Kimi Sweep] Tokenization: {'Subword (' + subword_model + ')' if use_subword_tokenization else 'Character-level'}")
    print(f"{'='*60}\n")
    
    X, y = [], []
    
    # Phase 1: Random initialization (8 dimensions now with kda_ratio)
    print(f"[Kimi Sweep] Phase 1: Random initialization ({n_init} trials)")
    for i in range(n_init):
        print(f"\n[Kimi Sweep] Init trial {i+1}/{n_init}")
        U = torch.rand(8, device=device)  # 8 dims: lr, dropout, kda_ratio, batch, block, embed, depth, heads
        params = decode(U, space)
        print(f"[Kimi Sweep] Trial {i+1} params:")
        for k, v in params.items():
            print(f"  {k}={v}")
        
        # Generate run name for WandB
        run_name = f"kimi-init-{i+1}-bs{params['batch_size']}-emb{params['embed_dim']}-d{params['depth']}"
        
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
                wandb_config={"sweep_trial": i+1, "sweep_phase": "init"},
                use_subword_tokenization=use_subword_tokenization,
                subword_model=subword_model,
            )
            score = stats["best_val"]
            X.append(encode(params, space))
            y.append(torch.tensor(score, device=device))
            print(f"[Kimi Sweep] Trial {i+1} result: val_loss={score:.4f}")
        except Exception as e:
            print(f"[Kimi Sweep] Trial {i+1} failed: {e}")
            # Use high penalty for failed trials
            X.append(encode(params, space))
            y.append(torch.tensor(100.0, device=device))  # High penalty
    
    X = torch.stack(X, dim=0)
    y = torch.stack(y, dim=0)
    best_so_far = float(y.min().item())
    print(f"\n[Kimi Sweep] Initialization complete. Best so far: {best_so_far:.4f}")
    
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
    
    idx = int(y.argmin().item())
    best_params = decode(X[idx], space)
    print(f"\n{'='*60}")
    print(f"[Kimi Sweep] Sweep complete!")
    print(f"[Kimi Sweep] Best params:")
    for k, v in best_params.items():
        print(f"  {k}={v}")
    print(f"[Kimi Sweep] Best val loss: {float(y.min().item()):.4f}")
    print(f"{'='*60}\n")
    
    return best_params, float(y.min().item())

