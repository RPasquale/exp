"""
Monte Carlo Tree Search (MCTS) for Kimi Linear Hybrid Architecture
Searches for optimal KDA:MLA ratio combinations using MCTS exploration.
"""

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import torch

from .train import train_run


@dataclass
class MCTSNode:
    """Node in MCTS search tree representing a configuration."""
    config: Dict  # Hyperparameters including kda_ratio
    visits: int = 0
    total_value: float = 0.0  # Sum of all rollout values (lower is better)
    best_value: float = float('inf')  # Best validation loss seen
    children: List['MCTSNode'] = None
    parent: Optional['MCTSNode'] = None
    
    def __post_init__(self):
        if self.children is None:
            self.children = []
    
    @property
    def mean_value(self) -> float:
        """Mean validation loss."""
        return self.total_value / max(1, self.visits)
    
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


class KimiMCTSSweep:
    """MCTS-based search for optimal Kimi Linear hybrid configurations."""
    
    def __init__(
        self,
        base_config: Dict,
        kda_ratio_options: Tuple[int, ...] = (1, 2, 3, 4, 5, 6),
        other_configs: Optional[List[Dict]] = None,
        exploration_weight: float = 1.414,  # sqrt(2) for UCB
        max_depth: int = 3,
    ):
        """
        Args:
            base_config: Base configuration (will be modified)
            kda_ratio_options: KDA:MLA ratios to explore
            other_configs: Other hyperparameter variations to try
            exploration_weight: UCB exploration constant
            max_depth: Maximum tree depth
        """
        self.base_config = base_config
        self.kda_ratio_options = kda_ratio_options
        self.other_configs = other_configs or []
        self.exploration_weight = exploration_weight
        self.max_depth = max_depth
        
        # Root node
        self.root = MCTSNode(config=base_config.copy())
        self.all_evaluated = {}  # config_hash -> (value, config)
    
    def _config_hash(self, config: Dict) -> str:
        """Create hashable representation of config."""
        key_params = ['kda_ratio', 'embed_dim', 'depth', 'num_heads', 'batch_size', 'block_size']
        parts = [f"{k}={config.get(k, 'default')}" for k in key_params]
        return "|".join(sorted(parts))
    
    def _expand_node(self, node: MCTSNode) -> List[MCTSNode]:
        """Generate child configurations from a node."""
        children = []
        
        # Expand by varying KDA ratio (primary focus)
        for kda_ratio in self.kda_ratio_options:
            child_config = node.config.copy()
            child_config['kda_ratio'] = kda_ratio
            config_hash = self._config_hash(child_config)
            
            # Skip if already evaluated
            if config_hash not in self.all_evaluated:
                child = MCTSNode(config=child_config, parent=node)
                children.append(child)
        
        # Also expand with other config variations if provided
        for other_config in self.other_configs[:2]:  # Limit to 2 variations
            child_config = node.config.copy()
            child_config.update(other_config)
            config_hash = self._config_hash(child_config)
            
            if config_hash not in self.all_evaluated:
                child = MCTSNode(config=child_config, parent=node)
                children.append(child)
        
        node.children = children
        return children
    
    def _select(self, node: MCTSNode, depth: int) -> MCTSNode:
        """Select node using UCB until leaf or max depth."""
        if depth >= self.max_depth or not node.children:
            return node
        
        # Select child with highest UCB
        best_child = max(node.children, key=lambda c: c.ucb_value(self.exploration_weight))
        return self._select(best_child, depth + 1)
    
    def _rollout(self, node: MCTSNode, output_dir: str, max_steps: int, eval_interval: int,
                 use_grpo: bool, grpo_weight: float, grpo_interval: int,
                 grpo_metrics: List[str], early_stopping_patience: int,
                 wandb_project: str, wandb_run_name: str,
                 use_subword_tokenization: bool = False, subword_model: str = "gpt2") -> float:
        """Run training and return validation loss."""
        config = node.config
        config_hash = self._config_hash(config)
        
        # Check cache
        if config_hash in self.all_evaluated:
            return self.all_evaluated[config_hash][0]
        
        print(f"\n[MCTS] Rollout config: kda_ratio={config.get('kda_ratio', 3)}")
        print(f"  embed_dim={config.get('embed_dim', 192)}, depth={config.get('depth', 5)}")
        print(f"  batch_size={config.get('batch_size', 12)}, block_size={config.get('block_size', 128)}")
        
        try:
            stats = train_run(
                output_dir=output_dir,
                block_size=config.get('block_size', 128),
                embed_dim=config.get('embed_dim', 192),
                depth=config.get('depth', 5),
                num_heads=config.get('num_heads', 6),
                batch_size=config.get('batch_size', 12),
                lr=config.get('lr', 3e-4),
                dropout=config.get('dropout', 0.1),
                max_steps=max_steps,
                eval_interval=eval_interval,
                use_kimi_linear=True,
                kda_ratio=config.get('kda_ratio', 3),
                use_grpo=use_grpo,
                grpo_weight=grpo_weight,
                grpo_interval=grpo_interval,
                grpo_metrics=grpo_metrics,
                grpo_generation_length=min(16, config.get('block_size', 128) // 8),
                early_stopping_patience=early_stopping_patience,
                wandb_project=wandb_project,
                wandb_run_name=wandb_run_name,
                wandb_config={"mcts_config": config, "mcts_rollout": True},
                use_subword_tokenization=use_subword_tokenization,
                subword_model=subword_model,
            )
            val_loss = stats["best_val"]
            self.all_evaluated[config_hash] = (val_loss, config)
            return val_loss
        except Exception as e:
            print(f"[MCTS] Rollout failed: {e}")
            val_loss = 100.0  # High penalty
            self.all_evaluated[config_hash] = (val_loss, config)
            return val_loss
    
    def _backpropagate(self, node: MCTSNode, value: float):
        """Backpropagate result up the tree."""
        current = node
        while current is not None:
            current.visits += 1
            current.total_value += value
            if value < current.best_value:
                current.best_value = value
            current = current.parent
    
    def search(
        self,
        output_dir: str,
        n_iterations: int = 50,
        max_steps: int = 10000,
        eval_interval: int = 100,
        use_grpo: bool = True,
        grpo_weight: float = 0.3,
        grpo_interval: int = 30,
        grpo_metrics: Optional[List[str]] = None,
        early_stopping_patience: int = 50,
        wandb_project: str = "kimi-mcts-sweep",
        use_subword_tokenization: bool = False,
        subword_model: str = "gpt2",
    ):
        """Run MCTS search."""
        if grpo_metrics is None:
            grpo_metrics = ["perplexity", "diversity", "length"]
        
        print(f"\n{'='*60}")
        print(f"[MCTS] Starting Monte Carlo Tree Search")
        print(f"[MCTS] Iterations: {n_iterations}")
        print(f"[MCTS] KDA:MLA ratio options: {self.kda_ratio_options}")
        print(f"[MCTS] Exploration weight: {self.exploration_weight}")
        print(f"{'='*60}\n")
        
        best_overall = float('inf')
        best_config = None
        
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
            
            # Print tree stats
            if (iteration + 1) % 10 == 0:
                print(f"\n[MCTS] Tree stats after {iteration+1} iterations:")
                print(f"  Root visits: {self.root.visits}")
                print(f"  Best value: {best_overall:.4f}")
                print(f"  Evaluated configs: {len(self.all_evaluated)}")
                
                # Show top KDA ratios
                kda_stats = defaultdict(list)
                for val, config in self.all_evaluated.values():
                    kda_stats[config.get('kda_ratio', 3)].append(val)
                
                print(f"  KDA ratio performance:")
                for kda_ratio in sorted(kda_stats.keys()):
                    values = kda_stats[kda_ratio]
                    mean_val = sum(values) / len(values)
                    print(f"    {kda_ratio}:1 -> {mean_val:.4f} (n={len(values)})")
        
        print(f"\n{'='*60}")
        print(f"[MCTS] Search complete!")
        print(f"[MCTS] Best validation loss: {best_overall:.4f}")
        print(f"[MCTS] Best configuration:")
        for k, v in best_config.items():
            print(f"  {k}: {v}")
        print(f"{'='*60}\n")
        
        return best_config, best_overall


def run_kimi_mcts_sweep(
    output_dir: str,
    base_config: Optional[Dict] = None,
    n_iterations: int = 50,
    kda_ratio_options: Tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    max_steps: int = 10000,
    eval_interval: int = 100,
    use_grpo: bool = True,
    grpo_weight: float = 0.3,
    grpo_interval: int = 30,
    grpo_metrics: Optional[List[str]] = None,
    early_stopping_patience: int = 50,
    wandb_project: str = "kimi-mcts-sweep",
    use_subword_tokenization: bool = False,
    subword_model: str = "gpt2",
):
    """Run MCTS sweep for Kimi Linear hybrid architecture."""
    if base_config is None:
        base_config = {
            "embed_dim": 192,
            "depth": 5,
            "num_heads": 6,
            "batch_size": 12,
            "block_size": 128,
            "lr": 3e-4,
            "dropout": 0.1,
            "kda_ratio": 3,  # Will be varied
        }
    
    # Generate some other config variations
    other_configs = []
    for embed_dim in [128, 160, 192]:
        for depth in [4, 5, 6]:
            if embed_dim == 192 and depth == 5:  # Skip base
                continue
            other_configs.append({
                "embed_dim": embed_dim,
                "depth": depth,
            })
    
    mcts = KimiMCTSSweep(
        base_config=base_config,
        kda_ratio_options=kda_ratio_options,
        other_configs=other_configs[:6],  # Limit variations
        exploration_weight=1.414,
        max_depth=2,
    )
    
    return mcts.search(
        output_dir=output_dir,
        n_iterations=n_iterations,
        max_steps=max_steps,
        eval_interval=eval_interval,
        use_grpo=use_grpo,
        grpo_weight=grpo_weight,
        grpo_interval=grpo_interval,
        grpo_metrics=grpo_metrics,
        early_stopping_patience=early_stopping_patience,
        wandb_project=wandb_project,
        use_subword_tokenization=use_subword_tokenization,
        subword_model=subword_model,
    )

