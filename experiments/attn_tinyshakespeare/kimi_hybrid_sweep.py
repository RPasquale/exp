"""
Hybrid Bayesian Optimization + MCTS for Kimi Linear Architecture
Combines MCTS for discrete KDA:MLA ratio selection with BO for continuous hyperparameter optimization.
"""

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import torch

from .bo import TinyGP, ei, acq_opt
from .train import train_run
from .kimi_sweep import KimiSweepSpace, encode, decode


@dataclass
class HybridMCTSNode:
    """MCTS node for KDA ratio exploration."""
    kda_ratio: int  # The KDA:MLA ratio (1, 2, 3, 4, 5, 6)
    visits: int = 0
    total_value: float = 0.0  # Sum of all losses (lower is better)
    best_value: float = float('inf')  # Best validation loss seen
    children: List['HybridMCTSNode'] = None
    parent: Optional['HybridMCTSNode'] = None
    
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
            return float('inf')  # Unexplored nodes get priority
        if self.parent is None:
            return -self.mean_value  # Root node
        exploitation = -self.mean_value  # Negative because lower is better
        exploration = exploration_weight * math.sqrt(
            math.log(self.parent.visits) / self.visits
        )
        return exploitation + exploration


class HybridBO_MCTSSweep:
    """
    Hybrid search combining MCTS (discrete KDA ratio) + BO (continuous hyperparameters).
    
    Strategy:
    - MCTS explores which KDA:MLA ratio to try
    - BO optimizes continuous hyperparameters (lr, dropout, batch, etc.) for that ratio
    - Each KDA ratio gets its own GP model that learns ratio-specific patterns
    """
    
    def __init__(
        self,
        base_config: Dict,
        kda_ratio_options: Tuple[int, ...] = (1, 2, 3, 4, 5, 6),
        exploration_weight: float = 1.414,  # sqrt(2) for UCB
        bo_init_per_ratio: int = 3,  # Initial BO trials per ratio
        bo_dim: int = 7,  # Continuous params: lr, dropout, batch, block, embed, depth, heads
    ):
        """
        Args:
            base_config: Base configuration
            kda_ratio_options: KDA:MLA ratios to explore
            exploration_weight: UCB exploration constant
            bo_init_per_ratio: Initial random trials for BO per ratio
            bo_dim: Dimension of continuous hyperparameter space
        """
        self.base_config = base_config
        self.kda_ratio_options = kda_ratio_options
        self.exploration_weight = exploration_weight
        self.bo_init_per_ratio = bo_init_per_ratio
        self.bo_dim = bo_dim
        
        # Create MCTS tree: root -> one node per KDA ratio
        self.root = HybridMCTSNode(kda_ratio=0)  # Dummy root
        for kda_ratio in kda_ratio_options:
            node = HybridMCTSNode(kda_ratio=kda_ratio, parent=self.root)
            self.root.children.append(node)
        
        # Each KDA ratio gets its own GP model for continuous optimization
        self.gp_models: Dict[int, TinyGP] = {}  # kda_ratio -> GP model
        self.bo_data: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}  # kda_ratio -> (X, y)
        self.space = KimiSweepSpace()
        
        # Cache for evaluated configs
        self.all_evaluated: Dict[str, float] = {}  # config_hash -> loss
    
    def _config_hash(self, params: Dict) -> str:
        """Create hashable representation of config."""
        key_params = ['kda_ratio', 'lr', 'dropout', 'batch_size', 'block_size', 
                     'embed_dim', 'depth', 'num_heads']
        parts = [f"{k}={params.get(k, 'default')}" for k in key_params]
        return "|".join(sorted(parts))
    
    def _encode_continuous(self, params: Dict) -> torch.Tensor:
        """Encode continuous hyperparameters (excluding kda_ratio)."""
        # Create temporary dict with kda_ratio for encoding function
        temp_params = params.copy()
        if 'kda_ratio' not in temp_params:
            temp_params['kda_ratio'] = self.kda_ratio_options[0]  # Dummy for encoding
        
        encoded = encode(temp_params, self.space)
        # Return only continuous dimensions (exclude kda_ratio which is index 2)
        # Dimensions: [lr, dropout, kda_ratio, batch, block, embed, depth, heads]
        # We want: [lr, dropout, batch, block, embed, depth, heads]
        indices = [0, 1, 3, 4, 5, 6, 7]
        return encoded[indices]
    
    def _decode_continuous(self, U: torch.Tensor, kda_ratio: int) -> Dict:
        """Decode continuous hyperparameters and add kda_ratio."""
        # Reconstruct full 8D vector
        full_U = torch.zeros(8, device=U.device)
        full_U[0] = U[0]  # lr
        full_U[1] = U[1]  # dropout
        full_U[2] = self.kda_ratio_options.index(kda_ratio) / (len(self.kda_ratio_options) - 1)  # kda_ratio
        full_U[3] = U[2]  # batch
        full_U[4] = U[3]  # block
        full_U[5] = U[4]  # embed
        full_U[6] = U[5]  # depth
        full_U[7] = U[6]  # heads
        
        params = decode(full_U, self.space)
        params['kda_ratio'] = kda_ratio  # Ensure correct ratio
        return params
    
    def _bo_optimize_for_ratio(
        self,
        kda_ratio: int,
        device: torch.device
    ) -> Dict:
        """Use BO to optimize continuous hyperparameters for a specific KDA ratio."""
        # Get or create GP model for this ratio
        if kda_ratio not in self.gp_models:
            self.gp_models[kda_ratio] = TinyGP(dim=self.bo_dim).to(device)
            self.bo_data[kda_ratio] = (torch.empty(0, self.bo_dim, device=device),
                                       torch.empty(0, device=device))
        
        gp = self.gp_models[kda_ratio]
        X, y = self.bo_data[kda_ratio]
        
        # If we have data, use GP to suggest next point
        if X.size(0) > 0:
            gp.fit(X, y, steps=120, lr=0.05)
            best = float(y.min().item())
            
            def acq_fun(U: torch.Tensor):
                mu, var = gp.posterior(U)
                return ei(mu, var, best)
            
            # Optimize acquisition function
            U_next = acq_opt(acq_fun, dim=self.bo_dim, starts=32, steps=100, lr=0.05, device=device)
            params = self._decode_continuous(U_next, kda_ratio)
        else:
            # No data yet, random initialization
            U_random = torch.rand(self.bo_dim, device=device)
            params = self._decode_continuous(U_random, kda_ratio)
        
        return params
    
    def _select_kda_ratio(self) -> HybridMCTSNode:
        """MCTS selection: pick which KDA ratio to explore."""
        if not self.root.children:
            raise ValueError("No KDA ratio nodes available")
        
        # Select child with highest UCB
        best_child = max(self.root.children, key=lambda c: c.ucb_value(self.exploration_weight))
        return best_child
    
    def _evaluate_config(
        self,
        params: Dict,
        output_dir: str,
        max_steps: int,
        eval_interval: int,
        use_grpo: bool,
        grpo_weight: float,
        grpo_interval: int,
        grpo_metrics: List[str],
        early_stopping_patience: int,
        wandb_project: str,
        wandb_run_name: str,
        use_subword_tokenization: bool = False,
        subword_model: str = "gpt2",
    ) -> float:
        """Train and evaluate a configuration."""
        config_hash = self._config_hash(params)
        
        # Check cache
        if config_hash in self.all_evaluated:
            return self.all_evaluated[config_hash]
        
        print(f"\n[Hybrid] Evaluating: kda_ratio={params['kda_ratio']}")
        print(f"  lr={params['lr']:.2e}, dropout={params['dropout']:.3f}")
        print(f"  batch={params['batch_size']}, embed={params['embed_dim']}, depth={params['depth']}")
        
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
                grpo_generation_length=min(16, params["block_size"] // 8),
                early_stopping_patience=early_stopping_patience,
                wandb_project=wandb_project,
                wandb_run_name=wandb_run_name,
                wandb_config={"hybrid_sweep": True, "kda_ratio": params["kda_ratio"]},
                use_subword_tokenization=use_subword_tokenization,
                subword_model=subword_model,
            )
            val_loss = stats["best_val"]
            self.all_evaluated[config_hash] = val_loss
            return val_loss
        except Exception as e:
            print(f"[Hybrid] Evaluation failed: {e}")
            val_loss = 100.0  # High penalty
            self.all_evaluated[config_hash] = val_loss
            return val_loss
    
    def _backpropagate(self, node: HybridMCTSNode, value: float):
        """Backpropagate loss value up MCTS tree."""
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
        wandb_project: str = "kimi-hybrid-sweep",
        use_subword_tokenization: bool = False,
        subword_model: str = "gpt2",
    ):
        """Run hybrid BO+MCTS search."""
        if grpo_metrics is None:
            grpo_metrics = ["perplexity", "diversity", "length"]
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        
        print(f"\n{'='*60}")
        print(f"[Hybrid BO+MCTS] Starting hybrid search")
        print(f"[Hybrid] Total iterations: {n_iterations}")
        print(f"[Hybrid] KDA:MLA ratio options: {self.kda_ratio_options}")
        print(f"[Hybrid] BO init per ratio: {self.bo_init_per_ratio}")
        print(f"[Hybrid] Tokenization: {'Subword' if use_subword_tokenization else 'Character-level'}")
        print(f"[Hybrid] WandB project: {wandb_project}")
        print(f"{'='*60}\n")
        
        best_overall = float('inf')
        best_config = None
        
        # Phase 1: Initialize BO for each ratio with random trials
        print(f"[Hybrid] Phase 1: Initializing BO for each KDA ratio...")
        for kda_ratio in self.kda_ratio_options:
            node = next(n for n in self.root.children if n.kda_ratio == kda_ratio)
            print(f"\n[Hybrid] Initializing kda_ratio={kda_ratio}:1")
            
            for init_idx in range(self.bo_init_per_ratio):
                params = self._bo_optimize_for_ratio(kda_ratio, device)
                run_name = f"hybrid-init-kda{kda_ratio}-{init_idx+1}"
                
                loss = self._evaluate_config(
                    params, output_dir, max_steps, eval_interval,
                    use_grpo, grpo_weight, grpo_interval, grpo_metrics,
                    early_stopping_patience, wandb_project, run_name,
                    use_subword_tokenization, subword_model
                )
                
                # Update BO data
                X_cont = self._encode_continuous(params).unsqueeze(0)
                if self.bo_data[kda_ratio][0].size(0) == 0:
                    self.bo_data[kda_ratio] = (X_cont, torch.tensor([loss], device=device))
                else:
                    X_old, y_old = self.bo_data[kda_ratio]
                    self.bo_data[kda_ratio] = (
                        torch.cat([X_old, X_cont], dim=0),
                        torch.cat([y_old, torch.tensor([loss], device=device)])
                    )
                
                # Update MCTS node
                self._backpropagate(node, loss)
                
                if loss < best_overall:
                    best_overall = loss
                    best_config = params.copy()
                    print(f"[Hybrid] New best! kda_ratio={kda_ratio}, loss={loss:.4f}")
        
        print(f"\n[Hybrid] Initialization complete. Best so far: {best_overall:.4f}")
        
        # Phase 2: Hybrid search loop
        print(f"\n[Hybrid] Phase 2: Hybrid BO+MCTS search ({n_iterations} iterations)")
        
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
            
            # Print stats every 10 iterations
            if (iteration + 1) % 10 == 0:
                print(f"\n[Hybrid] Progress after {iteration+1} iterations:")
                print(f"  Best overall: {best_overall:.4f}")
                print(f"  KDA ratio statistics:")
                for node in sorted(self.root.children, key=lambda n: n.kda_ratio):
                    if node.visits > 0:
                        print(f"    {node.kda_ratio}:1 -> visits={node.visits}, "
                              f"mean={node.mean_value:.4f}, best={node.best_value:.4f}")
        
        print(f"\n{'='*60}")
        print(f"[Hybrid] Search complete!")
        print(f"[Hybrid] Best validation loss: {best_overall:.4f}")
        print(f"[Hybrid] Best configuration:")
        for k, v in best_config.items():
            print(f"  {k}: {v}")
        print(f"{'='*60}\n")
        
        return best_config, best_overall


def run_hybrid_sweep(
    output_dir: str,
    base_config: Optional[Dict] = None,
    n_iterations: int = 50,
    kda_ratio_options: Tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    bo_init_per_ratio: int = 3,
    max_steps: int = 10000,
    eval_interval: int = 100,
    use_grpo: bool = True,
    grpo_weight: float = 0.3,
    grpo_interval: int = 30,
    grpo_metrics: Optional[List[str]] = None,
    early_stopping_patience: int = 50,
    wandb_project: str = "kimi-hybrid-sweep",
    use_subword_tokenization: bool = False,
    subword_model: str = "gpt2",
):
    """Run hybrid BO+MCTS sweep for Kimi Linear."""
    if base_config is None:
        base_config = {
            "embed_dim": 192,
            "depth": 5,
            "num_heads": 6,
            "batch_size": 12,
            "block_size": 128,
            "lr": 3e-4,
            "dropout": 0.1,
        }
    
    sweeper = HybridBO_MCTSSweep(
        base_config=base_config,
        kda_ratio_options=kda_ratio_options,
        exploration_weight=1.414,
        bo_init_per_ratio=bo_init_per_ratio,
        bo_dim=7,  # lr, dropout, batch, block, embed, depth, heads
    )
    
    return sweeper.search(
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

