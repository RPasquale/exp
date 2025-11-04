import os
from typing import List, Tuple, Dict, Any, Union

try:
    import matplotlib.pyplot as plt
    import numpy as np
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def plot_training_log(log: Union[List[Tuple[int, float, float]], List[Dict[str, Any]]], out_path: str):
    if not log:
        return
    if not HAS_MATPLOTLIB:
        print(f"Warning: matplotlib not available, skipping plot save to {out_path}")
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
    # Handle both old format (tuple) and new format (dict)
    if isinstance(log[0], dict):
        steps = [entry["step"] for entry in log]
        train_losses = [entry["train_loss"] for entry in log]
        val_losses = [entry["val_loss"] for entry in log]
        loss_components = [entry.get("loss_components", {}) for entry in log]
    else:
        # Old format: (step, train_loss, val_loss)
        steps = [s for s, _, _ in log]
        train_losses = [tl for _, tl, _ in log]
        val_losses = [vl for _, _, vl in log]
        loss_components = [{} for _ in log]
    
    # Extract GRPO metrics
    grpo_metrics = set()
    grpo_rewards = {}  # metric_name -> [values]
    grpo_losses = {}   # metric_name -> [values]
    
    for lc in loss_components:
        if lc:
            # Find all GRPO reward metrics
            for key in lc:
                if key.startswith("grpo_") and key.endswith("_reward_mean"):
                    metric = key.replace("grpo_", "").replace("_reward_mean", "")
                    if metric not in grpo_rewards:
                        grpo_rewards[metric] = []
                        grpo_losses[metric] = []
                        grpo_metrics.add(metric)
            
            # Extract values
            for metric in grpo_metrics:
                reward_key = f"grpo_{metric}_reward_mean"
                loss_key = f"grpo_loss_{metric}"
                grpo_rewards[metric].append(lc.get(reward_key, np.nan))
                grpo_losses[metric].append(lc.get(loss_key, np.nan))
    
    # Create subplots
    n_plots = 2  # Losses + GRPO rewards
    if grpo_metrics:
        n_plots += 1  # GRPO losses per metric
    
    fig = plt.figure(figsize=(14, 5 * n_plots))
    
    # Plot 1: Train/Val Losses
    ax1 = plt.subplot(n_plots, 1, 1)
    ax1.plot(steps, train_losses, label="train loss (CE)", marker='o', markersize=3, alpha=0.7)
    ax1.plot(steps, val_losses, label="val loss", marker='s', markersize=3, alpha=0.7)
    
    # Add multi-token CE if available
    multi_token_ce = [lc.get("ce_multi", np.nan) for lc in loss_components]
    if not all(np.isnan(multi_token_ce)):
        ax1.plot(steps, multi_token_ce, label="train loss (multi-token CE)", marker='^', markersize=3, alpha=0.7, linestyle='--')
    
    ax1.set_xlabel("step")
    ax1.set_ylabel("loss")
    ax1.set_title("Training and Validation Losses")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: GRPO Rewards
    if grpo_metrics:
        ax2 = plt.subplot(n_plots, 1, 2)
        for metric in sorted(grpo_metrics):
            rewards = grpo_rewards[metric]
            # Only plot where we have valid values
            valid_mask = [not np.isnan(r) for r in rewards]
            if any(valid_mask):
                valid_steps = [s for s, v in zip(steps, valid_mask) if v]
                valid_rewards = [r for r, v in zip(rewards, valid_mask) if v]
                ax2.plot(valid_steps, valid_rewards, label=f"GRPO reward ({metric})", marker='o', markersize=3, alpha=0.7)
        ax2.set_xlabel("step")
        ax2.set_ylabel("reward")
        ax2.set_title("GRPO Rewards by Metric")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: GRPO Losses per Metric
        if n_plots > 2:
            ax3 = plt.subplot(n_plots, 1, 3)
            for metric in sorted(grpo_metrics):
                losses = grpo_losses[metric]
                valid_mask = [not np.isnan(l) for l in losses]
                if any(valid_mask):
                    valid_steps = [s for s, v in zip(steps, valid_mask) if v]
                    valid_losses = [l for l, v in zip(losses, valid_mask) if v]
                    ax3.plot(valid_steps, valid_losses, label=f"GRPO loss ({metric})", marker='s', markersize=3, alpha=0.7)
            ax3.set_xlabel("step")
            ax3.set_ylabel("loss")
            ax3.set_title("GRPO Losses by Metric")
            ax3.legend()
            ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


