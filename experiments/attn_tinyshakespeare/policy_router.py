"""
Policy Router for Mixture of GRPO Experts
Routes inputs to specialized GRPO trainers based on distribution matching.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import numpy as np


@dataclass
class ExpertConfig:
    """Configuration for a specialized GRPO expert"""
    name: str
    metric_type: str  # 'bleu', 'rouge', 'perplexity', 'length', 'diversity', 'custom'
    weight: float = 1.0  # Mixture weight (learned or fixed)
    metric_params: Optional[Dict] = None
    grpo_config: Optional[Dict] = None


class DistributionMatcher:
    """
    Matches input distribution to expert distributions using various distance metrics.
    """
    
    @staticmethod
    def compute_distribution_features(sequences: torch.Tensor) -> torch.Tensor:
        """
        Compute distribution features from sequences.
        Features: mean, std, entropy, length distribution, token diversity
        
        Args:
            sequences: [B, T] token sequences
        
        Returns:
            [B, F] feature vectors
        """
        B = sequences.size(0)
        features = []
        
        for b in range(B):
            seq = sequences[b]
            
            # Basic stats
            mean_val = seq.float().mean().item()
            std_val = seq.float().std().item()
            seq_len = len(seq)
            
            # Token entropy
            unique, counts = torch.unique(seq, return_counts=True)
            probs = counts.float() / len(seq)
            entropy = -(probs * torch.log(probs + 1e-10)).sum().item()
            
            # Diversity (unique / total)
            diversity = len(unique) / len(seq) if len(seq) > 0 else 0.0
            
            # Common token ratio (top 10% tokens)
            if len(unique) > 0:
                top_k = max(1, len(unique) // 10)
                top_counts = torch.topk(counts, min(top_k, len(counts)))[0]
                common_ratio = top_counts.sum().item() / len(seq)
            else:
                common_ratio = 0.0
            
            features.append([mean_val, std_val, seq_len / 100.0, entropy / 10.0, diversity, common_ratio])
        
        return torch.tensor(features, device=sequences.device, dtype=torch.float32)
    
    @staticmethod
    def compute_distribution_distance(feat1: torch.Tensor, feat2: torch.Tensor, 
                                      metric: str = "euclidean") -> torch.Tensor:
        """
        Compute distance between feature distributions.
        
        Args:
            feat1: [N1, F] features
            feat2: [N2, F] features
            metric: 'euclidean', 'cosine', 'kl_divergence', 'wasserstein'
        
        Returns:
            Scalar distance
        """
        if metric == "euclidean":
            # Mean feature difference
            mean1 = feat1.mean(dim=0)
            mean2 = feat2.mean(dim=0)
            return torch.norm(mean1 - mean2).item()
        
        elif metric == "cosine":
            mean1 = feat1.mean(dim=0)
            mean2 = feat2.mean(dim=0)
            cos_sim = F.cosine_similarity(mean1.unsqueeze(0), mean2.unsqueeze(0))
            return (1.0 - cos_sim).item()
        
        elif metric == "kl_divergence":
            # Approximate KL divergence between distributions
            mean1, std1 = feat1.mean(dim=0), feat1.std(dim=0) + 1e-8
            mean2, std2 = feat2.mean(dim=0), feat2.std(dim=0) + 1e-8
            
            kl = torch.sum(
                torch.log(std2 / std1) + 
                (std1**2 + (mean1 - mean2)**2) / (2 * std2**2) - 0.5
            ).item()
            return max(0.0, kl)
        
        elif metric == "wasserstein":
            # Approximate Wasserstein distance
            mean1 = feat1.mean(dim=0)
            mean2 = feat2.mean(dim=0)
            std1 = feat1.std(dim=0)
            std2 = feat2.std(dim=0)
            
            wass = torch.norm(mean1 - mean2) + torch.norm(std1 - std2)
            return wass.item()
        
        else:
            raise ValueError(f"Unknown metric: {metric}")


class PolicyRouter(nn.Module):
    """
    Routes inputs to specialized GRPO experts based on distribution matching.
    
    Two modes:
    1. Distribution-based: Match input dist to expert's training distribution
    2. Learned routing: Trainable router network
    """
    
    def __init__(self, num_experts: int, feature_dim: int = 6, 
                 use_learned_routing: bool = False, hidden_dim: int = 64):
        super().__init__()
        self.num_experts = num_experts
        self.use_learned_routing = use_learned_routing
        
        if use_learned_routing:
            # Learned router network
            self.router_net = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, num_experts),
                nn.Softmax(dim=-1)
            )
        else:
            self.router_net = None
        
        # Track expert distributions (for distribution-based routing)
        self.expert_distributions: Dict[int, torch.Tensor] = {}
        self.expert_features: Dict[int, torch.Tensor] = {}
    
    def update_expert_distribution(self, expert_id: int, sequences: torch.Tensor):
        """Update the stored distribution for an expert"""
        features = DistributionMatcher.compute_distribution_features(sequences)
        if expert_id not in self.expert_features:
            self.expert_features[expert_id] = features
        else:
            # Running average
            self.expert_features[expert_id] = (
                0.9 * self.expert_features[expert_id] + 0.1 * features.mean(dim=0, keepdim=True)
            )
    
    def route(self, input_sequences: torch.Tensor, 
              method: str = "distribution_match") -> torch.Tensor:
        """
        Route inputs to experts.
        
        Args:
            input_sequences: [B, T] input sequences
            method: 'distribution_match', 'learned', 'uniform', 'weighted'
        
        Returns:
            [B, num_experts] routing weights (probabilities)
        """
        B = input_sequences.size(0)
        
        if method == "learned" and self.use_learned_routing and self.router_net is not None:
            # Learned routing via neural network
            features = DistributionMatcher.compute_distribution_features(input_sequences)
            weights = self.router_net(features)  # [B, num_experts]
            return weights
        
        elif method == "distribution_match":
            # Match input distribution to expert distributions
            input_features = DistributionMatcher.compute_distribution_features(input_sequences)
            weights = torch.zeros(B, self.num_experts, device=input_sequences.device)
            
            for b in range(B):
                input_feat = input_features[b:b+1]  # [1, F]
                
                # Compute distance to each expert
                distances = []
                for exp_id in range(self.num_experts):
                    if exp_id in self.expert_features:
                        exp_feat = self.expert_features[exp_id]  # [1, F] or [N, F]
                        if exp_feat.dim() == 1:
                            exp_feat = exp_feat.unsqueeze(0)
                        dist = DistributionMatcher.compute_distribution_distance(
                            input_feat, exp_feat, metric="euclidean"
                        )
                        distances.append(dist)
                    else:
                        distances.append(float('inf'))
                
                # Convert distances to probabilities (closer = higher prob)
                distances = torch.tensor(distances, device=input_sequences.device)
                
                # Softmax over negative distances (so closer = higher)
                if distances.min() < float('inf'):
                    weights[b] = F.softmax(-distances, dim=0)
                else:
                    # Uniform if no experts initialized
                    weights[b] = torch.ones(self.num_experts, device=input_sequences.device) / self.num_experts
            
            return weights
        
        elif method == "uniform":
            # Uniform routing
            return torch.ones(B, self.num_experts, device=input_sequences.device) / self.num_experts
        
        elif method == "weighted":
            # Fixed expert weights (can be optimized via Bayesian sweep)
            # This would come from configuration
            fixed_weights = torch.ones(self.num_experts) / self.num_experts
            return fixed_weights.unsqueeze(0).repeat(B, 1).to(input_sequences.device)
        
        else:
            raise ValueError(f"Unknown routing method: {method}")
    
    def forward(self, input_sequences: torch.Tensor, method: str = "distribution_match") -> torch.Tensor:
        """Forward pass through router"""
        return self.route(input_sequences, method)


class MixtureOfGRPOTrainers:
    """
    Manages multiple specialized GRPO trainers and routes inputs to them.
    Each expert is trained on a specific reward metric.
    """
    
    def __init__(self, experts: List[Tuple[str, object]],  # List of (name, GRPOTrainerLM)
                 router: PolicyRouter,
                 routing_method: str = "distribution_match",
                 update_router_distributions: bool = True):
        self.experts = experts  # List of (name, trainer) tuples
        self.router = router
        self.routing_method = routing_method
        self.update_router_distributions = update_router_distributions
    
    def step(self, input_ids: torch.Tensor, 
             rewards_fns: Dict[str, callable],
             generation_length: Optional[int] = None) -> Dict[str, Dict[str, float]]:
        """
        Perform GRPO step with mixture of experts.
        
        Args:
            input_ids: [B, T_in] input sequences
            rewards_fns: Dict mapping expert names to reward functions
            generation_length: Length of continuations to generate
        
        Returns:
            Dict mapping expert names to their step statistics
        """
        # Route inputs to experts
        routing_weights = self.router.route(input_ids, method=self.routing_method)  # [B, num_experts]
        
        all_stats = {}
        
        for exp_idx, (exp_name, trainer) in enumerate(self.experts):
            # Get routing weight for this expert
            exp_weight = routing_weights[:, exp_idx]  # [B]
            
            # Only process if any batch element has significant weight
            if exp_weight.mean() > 0.01:  # Threshold to skip negligible experts
                # Get reward function for this expert
                reward_fn = rewards_fns.get(exp_name)
                if reward_fn is None:
                    continue
                
                # Run GRPO step
                loss_tensor, stats = trainer.step(input_ids, reward_fn, generation_length)
                loss_val = float(loss_tensor.detach().item())
                stats = dict(stats)
                stats["loss"] = loss_val
                
                # Scale by routing weights (for mixture learning)
                for k, v in stats.items():
                    stats[k] = float(v) * exp_weight.mean().item()
                
                all_stats[exp_name] = stats
        
        # Update router distributions based on generated sequences
        if self.update_router_distributions:
            # This would be updated after generation - simplified for now
            pass
        
        return all_stats
    
    def get_expert_weights(self, input_ids: torch.Tensor) -> Dict[str, float]:
        """Get routing weights for given inputs"""
        routing_weights = self.router.route(input_ids, method=self.routing_method)
        weights_dict = {}
        for idx, (name, _) in enumerate(self.experts):
            weights_dict[name] = routing_weights[:, idx].mean().item()
        return weights_dict
