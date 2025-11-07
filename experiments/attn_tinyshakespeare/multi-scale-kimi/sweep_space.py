"""
Search space definition for Multi-Scale Kimi hyperparameter sweeps.

Conservative memory settings to prevent OOM errors.
"""

from dataclasses import dataclass
from typing import Dict

import torch


@dataclass
class MultiScaleKimiSweepSpace:
    """Conservative search space for Multi-Scale Kimi hyperparameters."""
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


def encode(params: Dict, space: MultiScaleKimiSweepSpace) -> torch.Tensor:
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
                       device=torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")), dtype=torch.float32)


def decode(U: torch.Tensor, space: MultiScaleKimiSweepSpace) -> Dict:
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

