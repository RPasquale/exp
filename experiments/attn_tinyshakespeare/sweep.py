from dataclasses import dataclass
from typing import Dict

import torch

from .bo import TinyGP, ei, acq_opt
from .train import train_run


@dataclass
class SweepSpace:
    lr_low: float = 1e-5
    lr_high: float = 3e-3
    lr_log: bool = True
    dropout_low: float = 0.0
    dropout_high: float = 0.3


def encode(params: Dict[str, float], space: SweepSpace) -> torch.Tensor:
    lr = params["lr"]; dropout = params["dropout"]
    if space.lr_log:
        u0 = (torch.log(torch.tensor(lr)) - torch.log(torch.tensor(space.lr_low))) / (
            torch.log(torch.tensor(space.lr_high)) - torch.log(torch.tensor(space.lr_low))
        )
    else:
        u0 = (lr - space.lr_low) / (space.lr_high - space.lr_low)
    u1 = (dropout - space.dropout_low) / (space.dropout_high - space.dropout_low)
    return torch.tensor([float(u0), float(u1)], device=torch.device("cuda" if torch.cuda.is_available() else "cpu"), dtype=torch.float32)


def decode(U: torch.Tensor, space: SweepSpace) -> Dict[str, float]:
    u0, u1 = [float(x) for x in U.tolist()]
    if space.lr_log:
        lr = float(torch.exp(torch.log(torch.tensor(space.lr_low)) + u0 * (torch.log(torch.tensor(space.lr_high)) - torch.log(torch.tensor(space.lr_low)))))
    else:
        lr = space.lr_low + u0 * (space.lr_high - space.lr_low)
    dropout = space.dropout_low + u1 * (space.dropout_high - space.dropout_low)
    return {"lr": float(lr), "dropout": float(dropout)}


def run_sweep(output_dir: str, base_cfg: Dict[str, float], n_init: int = 6, n_iter: int = 12):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    space = SweepSpace()
    
    print(f"\n{'='*60}")
    print(f"[Sweep] Starting Bayesian Optimization sweep")
    print(f"[Sweep] Initial random trials: {n_init}, GP-guided iterations: {n_iter}")
    print(f"[Sweep] Searching over: lr [{space.lr_low:.2e}, {space.lr_high:.2e}], dropout [{space.dropout_low:.3f}, {space.dropout_high:.3f}]")
    print(f"{'='*60}\n")
    X, y = [], []
    
    print(f"[Sweep] Phase 1: Random initialization ({n_init} trials)")
    for i in range(n_init):
        print(f"\n[Sweep] Init trial {i+1}/{n_init}")
        U = torch.rand(2, device=device)
        params = decode(U, space)
        print(f"[Sweep] Trial {i+1} params: lr={params['lr']:.2e}, dropout={params['dropout']:.3f}")
        cfg = dict(base_cfg)
        cfg.update(params)
        stats = train_run(output_dir, dropout=cfg["dropout"], lr=cfg["lr"],
                          block_size=int(base_cfg.get("block_size", 256)),
                          embed_dim=int(base_cfg.get("embed_dim", 256)),
                          depth=int(base_cfg.get("depth", 6)),
                          num_heads=int(base_cfg.get("num_heads", 8)),
                          batch_size=int(base_cfg.get("batch_size", 64)),
                          max_steps=int(base_cfg.get("max_steps", 500)),
                          eval_interval=int(base_cfg.get("eval_interval", 100)))
        score = stats["best_val"]  # minimize val loss
        X.append(encode(params, space)); y.append(torch.tensor(score, device=device))
        print(f"[Sweep] Trial {i+1} result: val_loss={score:.4f}")

    X = torch.stack(X, dim=0); y = torch.stack(y, dim=0)
    best_so_far = float(y.min().item())
    print(f"\n[Sweep] Initialization complete. Best so far: {best_so_far:.4f}")
    
    print(f"\n[Sweep] Phase 2: GP-guided acquisition ({n_iter} iterations)")
    gp = TinyGP(dim=2).to(device)

    for it in range(n_iter):
        print(f"\n[Sweep] Iteration {it+1}/{n_iter}")
        print(f"[Sweep] Fitting GP...")
        gp.fit(X, y, steps=120, lr=0.05)
        best = float(y.min().item())
        print(f"[Sweep] Current best: {best:.4f}")
        
        print(f"[Sweep] Optimizing acquisition function...")
        def acq_fun(U: torch.Tensor):
            mu, var = gp.posterior(U)
            return ei(mu, var, best)
        U_next = acq_opt(acq_fun, dim=2, starts=32, steps=100, lr=0.05, device=device)
        params = decode(U_next, space)
        print(f"[Sweep] Next candidate: lr={params['lr']:.2e}, dropout={params['dropout']:.3f}")
        
        cfg = dict(base_cfg)
        cfg.update(params)
        stats = train_run(output_dir, dropout=cfg["dropout"], lr=cfg["lr"],
                          block_size=int(base_cfg.get("block_size", 256)),
                          embed_dim=int(base_cfg.get("embed_dim", 256)),
                          depth=int(base_cfg.get("depth", 6)),
                          num_heads=int(base_cfg.get("num_heads", 8)),
                          batch_size=int(base_cfg.get("batch_size", 64)),
                          max_steps=int(base_cfg.get("max_steps", 500)),
                          eval_interval=int(base_cfg.get("eval_interval", 100)))
        score = stats["best_val"]
        X = torch.cat([X, encode(params, space).unsqueeze(0)], dim=0)
        y = torch.cat([y, torch.tensor([score], device=device)], dim=0)
        print(f"[Sweep] Iteration {it+1} result: val_loss={score:.4f}")
        if score < best_so_far:
            best_so_far = score
            print(f"[Sweep] New best found! val_loss={best_so_far:.4f}")

    idx = int(y.argmin().item())
    best_params = decode(X[idx], space)
    print(f"\n{'='*60}")
    print(f"[Sweep] Sweep complete!")
    print(f"[Sweep] Best params: lr={best_params['lr']:.2e}, dropout={best_params['dropout']:.3f}")
    print(f"[Sweep] Best val loss: {float(y.min().item()):.4f}")
    print(f"{'='*60}\n")
    return best_params, float(y.min().item())


