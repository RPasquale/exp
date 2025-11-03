"""
Bayesian Optimization for Mixture of Experts Configuration
Optimizes expert weights, routing parameters, and GRPO hyperparameters.
"""

from dataclasses import dataclass
from typing import Dict, List

import torch

from .bo import TinyGP, ei, acq_opt
from .mixture_training import MixtureConfig, ExpertConfig


@dataclass
class MixtureSweepSpace:
    """Search space for mixture of experts hyperparameters"""
    # Expert weights (sum to 1.0)
    expert_weight_low: float = 0.1
    expert_weight_high: float = 0.9
    
    # Routing parameters
    routing_temperature_low: float = 0.1  # Temperature for softmax routing
    routing_temperature_high: float = 10.0
    
    # GRPO parameters per expert
    grpo_beta_kl_low: float = 0.01
    grpo_beta_kl_high: float = 0.2
    grpo_M_low: int = 2
    grpo_M_high: int = 8


def encode_mixture_params(params: Dict[str, float], space: MixtureSweepSpace, 
                          num_experts: int) -> torch.Tensor:
    """Encode mixture parameters to unit cube for Bayesian optimization"""
    encoded = []
    
    # Expert weights (normalized to sum to 1)
    weights = [params.get(f"expert_{i}_weight", 1.0/num_experts) for i in range(num_experts)]
    total = sum(weights)
    weights = [w/total for w in weights]  # Normalize
    
    for i in range(num_experts - 1):  # Last weight is determined by others
        u = (weights[i] - space.expert_weight_low) / (space.expert_weight_high - space.expert_weight_low)
        encoded.append(u)
    
    # Routing temperature
    if "routing_temperature" in params:
        u = (params["routing_temperature"] - space.routing_temperature_low) / (
            space.routing_temperature_high - space.routing_temperature_low
        )
        encoded.append(u)
    
    # GRPO beta_kl per expert
    for i in range(num_experts):
        beta = params.get(f"expert_{i}_beta_kl", 0.05)
        u = (beta - space.grpo_beta_kl_low) / (space.grpo_beta_kl_high - space.grpo_beta_kl_low)
        encoded.append(u)
    
    # GRPO M per expert
    for i in range(num_experts):
        M = params.get(f"expert_{i}_M", 4)
        u = (M - space.grpo_M_low) / (space.grpo_M_high - space.grpo_M_low)
        encoded.append(u)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    
    return torch.tensor(encoded, device=device, dtype=torch.float32)


def decode_mixture_params(U: torch.Tensor, space: MixtureSweepSpace, 
                          num_experts: int) -> Dict[str, float]:
    """Decode from unit cube back to parameter space"""
    u_list = U.cpu().tolist()
    idx = 0
    
    params = {}
    
    # Decode expert weights
    weights = []
    for i in range(num_experts - 1):
        u = u_list[idx]
        weight = space.expert_weight_low + u * (space.expert_weight_high - space.expert_weight_low)
        weights.append(weight)
        params[f"expert_{i}_weight"] = weight
        idx += 1
    
    # Last weight ensures sum to 1
    last_weight = 1.0 - sum(weights)
    params[f"expert_{num_experts-1}_weight"] = max(0.0, min(1.0, last_weight))
    
    # Routing temperature
    if idx < len(u_list):
        u = u_list[idx]
        params["routing_temperature"] = (
            space.routing_temperature_low + 
            u * (space.routing_temperature_high - space.routing_temperature_low)
        )
        idx += 1
    
    # GRPO beta_kl per expert
    for i in range(num_experts):
        if idx < len(u_list):
            u = u_list[idx]
            beta = space.grpo_beta_kl_low + u * (space.grpo_beta_kl_high - space.grpo_beta_kl_low)
            params[f"expert_{i}_beta_kl"] = beta
            idx += 1
    
    # GRPO M per expert
    for i in range(num_experts):
        if idx < len(u_list):
            u = u_list[idx]
            M_val = space.grpo_M_low + u * (space.grpo_M_high - space.grpo_M_low)
            params[f"expert_{i}_M"] = int(round(M_val))
            idx += 1
    
    return params


def run_mixture_sweep(output_dir: str, base_cfg: Dict, 
                     expert_types: List[str],
                     n_init: int = 6, n_iter: int = 12) -> Dict[str, float]:
    """
    Run Bayesian optimization sweep for mixture of experts.
    
    Args:
        output_dir: Output directory
        base_cfg: Base training configuration
        expert_types: List of expert metric types
        n_init: Initial random trials
        n_iter: GP-guided iterations
    
    Returns:
        Best parameters found
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    
    space = MixtureSweepSpace()
    num_experts = len(expert_types)
    
    print(f"\n[MixtureSweep] Starting Bayesian optimization")
    print(f"[MixtureSweep] Optimizing {num_experts} experts: {expert_types}")
    print(f"[MixtureSweep] Initial trials: {n_init}, Iterations: {n_iter}\n")
    
    X, y = [], []
    
    # Initial random trials
    for i in range(n_init):
        print(f"[MixtureSweep] Init trial {i+1}/{n_init}")
        # Random parameters
        U = torch.rand(space.dim(num_experts), device=device)
        params = decode_mixture_params(U, space, num_experts)
        
        # Evaluate (this would call train_run with mixture config)
        # score = evaluate_mixture_config(params, base_cfg, expert_types, output_dir)
        score = 0.0  # Placeholder - would run actual training
        
        X.append(U)
        y.append(torch.tensor(score, device=device))
        print(f"[MixtureSweep] Trial {i+1} score: {score:.4f}")
    
    # GP-guided optimization
    X = torch.stack(X, dim=0)
    y = torch.stack(y, dim=0)
    gp = TinyGP(dim=X.size(1)).to(device)
    
    for it in range(n_iter):
        print(f"\n[MixtureSweep] Iteration {it+1}/{n_iter}")
        gp.fit(X, y, steps=120, lr=0.05)
        best = float(y.min().item())
        
        def acq_fun(U: torch.Tensor):
            mu, var = gp.posterior(U)
            return ei(mu, var, best)
        
        U_next = acq_opt(acq_fun, dim=X.size(1), starts=32, steps=100, lr=0.05, device=device)
        params = decode_mixture_params(U_next, space, num_experts)
        
        # Evaluate
        # score = evaluate_mixture_config(params, base_cfg, expert_types, output_dir)
        score = 0.0  # Placeholder
        
        X = torch.cat([X, U_next.unsqueeze(0)], dim=0)
        y = torch.cat([y, torch.tensor([score], device=device)], dim=0)
        
        print(f"[MixtureSweep] Iteration {it+1} score: {score:.4f}")
    
    # Return best
    idx = int(y.argmin().item())
    best_params = decode_mixture_params(X[idx], space, num_experts)
    
    print(f"\n[MixtureSweep] Best params: {best_params}\n")
    return best_params


# Add dimension calculation to space
MixtureSweepSpace.dim = lambda self, num_experts: (
    (num_experts - 1) +  # Expert weights
    1 +  # Routing temperature
    num_experts +  # GRPO beta_kl per expert
    num_experts    # GRPO M per expert
)

