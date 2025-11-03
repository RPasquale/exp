"""
Mixture of GRPO Experts Training
Trains multiple specialized policy gradients and routes inputs based on distribution matching.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from .grpo_trainer import GRPOTrainerLM, GRPOConfig
from .policy_router import PolicyRouter, ExpertConfig
from .reward_metrics import (
    create_bleu_reward_fn, create_rouge_reward_fn, create_perplexity_reward_fn,
    create_length_reward_fn, create_diversity_reward_fn
)
from .optim_utils import muon_param_groups


@dataclass
class MixtureConfig:
    """Configuration for mixture of experts"""
    experts: List[ExpertConfig]
    routing_method: str = "distribution_match"  # 'distribution_match', 'learned', 'uniform', 'weighted'
    use_learned_routing: bool = False
    update_expert_distributions: bool = True
    grpo_interval: int = 5
    grpo_weight: float = 0.3


def create_mixture_trainer(model: nn.Module, reference_model: nn.Module,
                           mixture_cfg: MixtureConfig,
                           muon_opt: Optional[torch.optim.Optimizer],
                           adamw_opt: Optional[torch.optim.Optimizer],
                           device: torch.device) -> Tuple[object, Dict[str, callable]]:
    """
    Create a mixture of GRPO trainers with specialized experts.
    
    Returns:
        (mixture_trainer, reward_functions_dict)
    """
    from .policy_router import MixtureOfGRPOTrainers
    
    # Create experts
    experts = []
    reward_fns = {}
    
    for exp_cfg in mixture_cfg.experts:
        # Create GRPO config for this expert
        grpo_cfg_dict = exp_cfg.grpo_config or {}
        grpo_cfg = GRPOConfig(
            group_M=grpo_cfg_dict.get('group_M', 4),
            beta_kl=grpo_cfg_dict.get('beta_kl', 0.05),
            max_grad_norm=grpo_cfg_dict.get('max_grad_norm', 1.0),
            temperature=grpo_cfg_dict.get('temperature', 1.0),
        )
        
        # Create trainer
        trainer = GRPOTrainerLM(model, reference_model, grpo_cfg, muon_opt, adamw_opt)
        experts.append((exp_cfg.name, trainer))
        
        # Create reward function for this expert
        metric_params = exp_cfg.metric_params or {}
        
        if exp_cfg.metric_type == 'bleu':
            reward_fns[exp_cfg.name] = create_bleu_reward_fn(
                reference_fn=None, weight=exp_cfg.weight
            )
        elif exp_cfg.metric_type == 'rouge':
            reward_fns[exp_cfg.name] = create_rouge_reward_fn(
                reference_fn=None, weight=exp_cfg.weight
            )
        elif exp_cfg.metric_type == 'perplexity':
            reward_fns[exp_cfg.name] = create_perplexity_reward_fn(
                model, weight=exp_cfg.weight
            )
        elif exp_cfg.metric_type == 'length':
            target_len = metric_params.get('target_length')
            reward_fns[exp_cfg.name] = create_length_reward_fn(
                target_length=target_len, weight=exp_cfg.weight
            )
        elif exp_cfg.metric_type == 'diversity':
            reward_fns[exp_cfg.name] = create_diversity_reward_fn(
                weight=exp_cfg.weight
            )
        else:
            raise ValueError(f"Unknown metric type: {exp_cfg.metric_type}")
    
    # Create router
    router = PolicyRouter(
        num_experts=len(experts),
        feature_dim=6,
        use_learned_routing=mixture_cfg.use_learned_routing
    ).to(device)
    
    # Create mixture trainer
    mixture_trainer = MixtureOfGRPOTrainers(
        experts=experts,
        router=router,
        routing_method=mixture_cfg.routing_method,
        update_router_distributions=mixture_cfg.update_expert_distributions
    )
    
    return mixture_trainer, reward_fns


def train_with_mixture(
    model: nn.Module, get_batch, train_ids: torch.Tensor, batch_size: int,
    device: torch.device, muon_opt, adamw_opt, max_steps: int,
    mixture_trainer: object, reward_fns: Dict[str, callable],
    mixture_cfg: MixtureConfig, eval_cb=None
):
    """
    Training loop with mixture of GRPO experts.
    """
    model.train()
    log = []
    
    for step in range(1, max_steps + 1):
        x, y = get_batch(train_ids, batch_size, device)
        total_loss = 0.0
        loss_components = {}
        
        # Cross-entropy loss (supervised learning)
        logits, ce_loss = model(x, y)
        ce_loss_scaled = (1.0 - mixture_cfg.grpo_weight) * ce_loss
        total_loss = total_loss + ce_loss_scaled
        loss_components["ce"] = float(ce_loss.item())
        
        # Mixture GRPO update
        if step % mixture_cfg.grpo_interval == 0:
            gen_len = min(x.size(1) // 2, 32)
            mixture_stats = mixture_trainer.step(x, reward_fns, generation_length=gen_len)
            
            # Aggregate stats from all experts
            total_grpo_loss = 0.0
            for exp_name, stats in mixture_stats.items():
                exp_loss = stats.get('loss', stats.get('grpo_loss', 0.0))
                total_grpo_loss += exp_loss
                # Log individual expert stats
                for k, v in stats.items():
                    loss_components[f"{exp_name}_{k}"] = v
            
            grpo_loss_scaled = mixture_cfg.grpo_weight * total_grpo_loss
            total_loss = total_loss + grpo_loss_scaled
            loss_components["grpo_total"] = total_grpo_loss
            
            # Get routing weights for logging
            routing_weights = mixture_trainer.get_expert_weights(x)
            loss_components["routing"] = routing_weights
        
        # Backward pass
        if total_loss != 0.0:
            if muon_opt is not None:
                muon_opt.zero_grad(set_to_none=True)
            if adamw_opt is not None:
                adamw_opt.zero_grad(set_to_none=True)
            
            total_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            if muon_opt is not None:
                muon_opt.step()
            if adamw_opt is not None:
                adamw_opt.step()
        
        # Logging
        train_loss = loss_components.get("ce", 0.0)
        if eval_cb is not None:
            maybe = eval_cb(step, train_loss, loss_components)
            if maybe is not None:
                log.append(maybe)
    
    return log
