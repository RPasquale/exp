"""
Training loop for multi-tokenization models.

Handles training on multiple tokenization levels simultaneously.
"""

import os
from typing import Dict, Optional, Callable, List, Sequence, Union

import torch
import torch.nn as nn

try:
    import wandb
    if hasattr(wandb, 'init'):
        WANDB_AVAILABLE = True
    else:
        wandb = None
        WANDB_AVAILABLE = False
except (ImportError, AttributeError):
    wandb = None
    WANDB_AVAILABLE = False

from .data import load_tiny_shakespeare
from .multi_tokenization import MultiTokenizer, make_multi_splits
from .kimi_multi_tokenization import MultiTokenizationKimiTransformer
from .grpo_trainer import GRPOTrainerLM, GRPOConfig
from .optim_utils import muon_param_groups
from .reward_metrics import (
    create_bleu_reward_fn, create_rouge_reward_fn, create_perplexity_reward_fn,
    create_length_reward_fn, create_diversity_reward_fn, create_distinct_n_reward_fn,
    create_meteor_reward_fn, create_cider_reward_fn
)


def get_device() -> torch.device:
    """Get best available device (MPS > CUDA > CPU)"""
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"[Device] Using MPS (Metal Performance Shaders)")
        return device
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[Device] Using CUDA")
        return device
    else:
        device = torch.device("cpu")
        print(f"[Device] WARNING: Using CPU (MPS/CUDA not available)")
        return device


def train_loop_multi_tokenization(
    model: nn.Module,
    get_batch: Callable,
    train_dict: Dict[str, torch.Tensor],
    batch_size: int,
    device: torch.device,
    muon_opt,
    adamw_opt,
    max_steps: int,
    eval_cb=None,
    eval_interval: int = 100,
    grpo_trainer: Optional[GRPOTrainerLM] = None,
    use_grpo: bool = False,
    grpo_interval: int = 5,
    grpo_weight: float = 0.5,
    multi_tokenizer: Optional[MultiTokenizer] = None,
    grpo_metrics: Optional[Sequence[str]] = None,
    multi_token_steps: Optional[List[int]] = None,
    grpo_generation_length: Optional[int] = None,
):
    """
    Training loop for multi-tokenization models.
    
    Args:
        model: Multi-tokenization model
        get_batch: Function that returns (x_dict, y_dict) batches
        train_dict: Dict of training data per tokenization level
        multi_tokenizer: MultiTokenizer instance for decoding
    """
    model.train()
    log = []
    
    steps = multi_token_steps or [1, 2, 4, 8]
    
    for step in range(1, max_steps + 1):
        if step == 1:
            print(f"[Train] Starting first training step (multi-tokenization)...", flush=True)
        
        # Get batch for all tokenization levels
        x_dict, y_dict = get_batch(train_dict, batch_size, device)
        
        if step == 1:
            print(f"[Train] Got multi-tokenization batch:")
            for level, x in x_dict.items():
                print(f"  {level}: x.shape={x.shape}, y.shape={y_dict[level].shape}")
        
        total_loss = 0.0
        loss_components = {}
        
        # Forward pass on all tokenization levels
        logits_dict, ce_loss = model(x_dict, y_dict, multi_token=True, prediction_steps=steps)
        
        if step == 1:
            print(f"[Train] Forward pass complete: ce_loss={float(ce_loss.item()):.4f}")
            print(f"[Train] Logits per level:")
            for level, logits in logits_dict.items():
                print(f"  {level}: {logits.shape}")
        
        ce_val = float(ce_loss.item())
        loss_components["ce_multi"] = ce_val
        loss_components["ce"] = ce_val
        loss_components["multi_token_steps"] = steps
        
        # Store per-level losses if available
        if hasattr(model, 'tokenization_weights'):
            for level in x_dict.keys():
                if level in logits_dict:
                    # Could compute per-level loss here if needed
                    pass
        
        ce_loss_scaled = (1.0 - grpo_weight) * ce_loss
        total_loss = total_loss + ce_loss_scaled
        
        # GRPO update (if enabled)
        if use_grpo and grpo_trainer is not None and step % grpo_interval == 0:
            # For multi-tokenization, use character level for GRPO (most granular)
            if 'char' in x_dict:
                x_grpo = x_dict['char']
                # Generate candidates and compute GRPO loss
                # (GRPO implementation would need to be adapted for multi-tokenization)
                pass
        
        # Backward pass
        if total_loss.requires_grad:
            muon_opt.zero_grad()
            adamw_opt.zero_grad()
            total_loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            muon_opt.step()
            adamw_opt.step()
        
        # Logging
        if step % 10 == 0 or step == 1:
            log_entry = {
                "step": step,
                "loss": float(total_loss.item()),
                **loss_components,
            }
            log.append(log_entry)
            
            if step == 1 or step % 100 == 0:
                print(f"[Train] Step {step}: loss={float(total_loss.item()):.4f}, ce={ce_val:.4f}")
        
        # Evaluation
        if eval_cb is not None and step % eval_interval == 0:
            eval_cb(step, model, log)
    
    return log


def train_run_multi_tokenization(
    output_dir: str,
    block_size: int = 256,
    embed_dim: int = 256,
    depth: int = 6,
    num_heads: int = 8,
    dropout: float = 0.1,
    batch_size: int = 64,
    lr: float = 3e-4,
    max_steps: int = 1000,
    eval_interval: int = 100,
    early_stopping_patience: Optional[int] = None,
    use_grpo: bool = False,
    grpo_weight: float = 0.3,
    grpo_interval: int = 5,
    grpo_group_M: int = 4,
    grpo_beta_kl: float = 0.05,
    grpo_generation_length: Optional[int] = None,
    grpo_metrics: Optional[Union[str, Sequence[str]]] = None,
    multi_token_steps: Optional[List[int]] = None,
    # Multi-tokenization options
    use_char: bool = True,
    use_subword: bool = True,
    use_word: bool = True,
    subword_model: str = "gpt2",
    tokenization_weights: Optional[Dict[str, float]] = None,
    # Kimi options
    kda_ratio: int = 3,
    kda_num_scales: int = 1,
    kda_use_learned_init: bool = True,
    kda_use_residual: bool = True,
    kda_use_adaptive_gates: bool = False,
    mla_use_rope: bool = True,
    mla_sparse_pattern: Optional[str] = "local_global",
    mla_local_window: int = 64,
    mla_global_stride: int = 8,
    device: Optional[torch.device] = None,
    wandb_project: Optional[str] = None,
    wandb_run_name: Optional[str] = None,
    wandb_config: Optional[Dict] = None,
) -> Dict[str, float]:
    """
    Train with multi-tokenization (character + subword + word levels).
    """
    if device is None:
        device = get_device()
    
    print(f"\n{'='*60}")
    print(f"[Train] Multi-Tokenization Training")
    print(f"[Train] Levels: char={use_char}, subword={use_subword}, word={use_word}")
    print(f"[Train] Config: block_size={block_size}, embed_dim={embed_dim}, depth={depth}, heads={num_heads}")
    print(f"[Train] Training: batch_size={batch_size}, lr={lr:.2e}, dropout={dropout:.3f}, max_steps={max_steps}")
    print(f"{'='*60}\n")
    
    os.makedirs(output_dir, exist_ok=True)
    text_all, text_test = load_tiny_shakespeare(os.path.join(output_dir, "data"))
    
    # Initialize multi-tokenizer
    multi_tokenizer = MultiTokenizer(
        text_all + text_test,
        use_char=use_char,
        use_subword=use_subword,
        use_word=use_word,
        subword_model=subword_model,
    )
    
    # Encode at all levels
    print(f"[Train] Encoding text at all tokenization levels...")
    encoded_all_dict = multi_tokenizer.encode_all(text_all)
    print(f"[Train] Encoded lengths:")
    for level, encoded in encoded_all_dict.items():
        print(f"  {level}: {len(encoded):,} tokens")
    
    # Create splits
    train_dict, val_dict, get_batch = make_multi_splits(encoded_all_dict, block_size)
    print(f"[Train] Train/val splits created")
    
    # Create model
    model = MultiTokenizationKimiTransformer(
        char_vocab_size=multi_tokenizer.char_vocab_size,
        subword_vocab_size=multi_tokenizer.subword_vocab_size,
        word_vocab_size=multi_tokenizer.word_vocab_size,
        block_size=block_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        dropout=dropout,
        kda_ratio=kda_ratio,
        use_char=use_char,
        use_subword=use_subword,
        use_word=use_word,
        tokenization_weights=tokenization_weights,
        kda_num_scales=kda_num_scales,
        kda_use_learned_init=kda_use_learned_init,
        kda_use_residual=kda_use_residual,
        kda_use_adaptive_gates=kda_use_adaptive_gates,
        mla_use_rope=mla_use_rope,
        mla_sparse_pattern=mla_sparse_pattern,
        mla_local_window=mla_local_window,
        mla_global_stride=mla_global_stride,
    ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Train] Model parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    
    # Setup optimizers
    muon, adamw = muon_param_groups(model, lr=lr, weight_decay=0.1)
    
    # Evaluation callback
    best_val = float('inf')
    steps_since_improvement = 0
    
    def eval_cb(step: int, model: nn.Module, log: list):
        nonlocal best_val, steps_since_improvement
        
        model.eval()
        total_val_loss = 0.0
        n_val_batches = 10
        
        with torch.no_grad():
            for _ in range(n_val_batches):
                x_dict, y_dict = get_batch(val_dict, batch_size, device)
                _, val_loss = model(x_dict, y_dict, multi_token=True, prediction_steps=multi_token_steps or [1, 2, 4, 8])
                total_val_loss += val_loss.item()
        
        avg_val_loss = total_val_loss / n_val_batches
        
        if avg_val_loss < best_val - 1e-6:
            best_val = avg_val_loss
            steps_since_improvement = 0
        else:
            steps_since_improvement += 1
        
        log[-1]["val_loss"] = avg_val_loss
        log[-1]["best_val"] = best_val
        
        print(f"[Eval] Step {step}: val_loss={avg_val_loss:.4f}, best={best_val:.4f}")
        
        model.train()
        
        # Early stopping
        if early_stopping_patience is not None and steps_since_improvement >= early_stopping_patience:
            print(f"[Eval] Early stopping: no improvement for {early_stopping_patience} evaluations")
            return True
        
        return False
    
    # Training loop
    log = train_loop_multi_tokenization(
        model, get_batch, train_dict, batch_size, device,
        muon, adamw, max_steps, eval_cb, eval_interval,
        None,  # grpo_trainer (not implemented yet for multi-tokenization)
        use_grpo, grpo_interval, grpo_weight,
        multi_tokenizer, grpo_metrics, multi_token_steps, grpo_generation_length,
    )
    
    return {
        "log": log,
        "best_val": best_val,
    }

