"""
Complete Training Script for Multi-Scale Kimi

This is a self-contained training script with ALL enhanced features:
- Multi-tokenization (character + subword + word)
- Multi-token prediction (permanent)
- Enhanced KDA with all improvements
- Enhanced MLA with RoPE and sparse attention
- GRPO training support
"""

import os
from typing import Dict, Optional, Callable, List, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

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

from model import MultiTokenizationKimiTransformer
from data import load_tiny_shakespeare, MultiTokenizer, make_multi_splits
from grpo_trainer import GRPOTrainerLM, GRPOConfig
from optim_utils import muon_param_groups
from reward_metrics import (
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


def train_loop(model: nn.Module, get_batch, train_ids, batch_size: int, device: torch.device,
               muon_opt, adamw_opt, max_steps: int, eval_cb=None, eval_interval: int = 100,
               grpo_trainer: Optional[GRPOTrainerLM] = None,
               use_grpo: bool = False, grpo_interval: int = 5, grpo_weight: float = 0.5,
               tokenizer=None, grpo_metrics: Optional[Sequence[str]] = None,
               use_multi_token: bool = True, multi_token_steps: Optional[List[int]] = None,
               grpo_generation_length: Optional[int] = None,
               use_multi_tokenization: bool = True,
               wandb_run=None, log_interval: int = 5):  # Log to WandB every N steps
    """
    Training loop for multi-tokenization models.
    """
    model.train()
    log = []
    
    def compute_reward_fn(model) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Default reward: mean log-probability of generated tokens."""
        def reward_fn(input_ids: torch.Tensor, generated_ids: torch.Tensor) -> torch.Tensor:
            B = input_ids.size(0)
            full_seq = torch.cat([input_ids, generated_ids], dim=1).to(device)
            gen_len = generated_ids.size(1)
            if gen_len == 0:
                return torch.zeros(B, device=device)
            max_ctx = getattr(model, "block_size", full_seq.size(1))
            if full_seq.size(1) > max_ctx:
                full_seq = full_seq[:, -max_ctx:]
            with torch.no_grad():
                # Multi-tokenization model uses dict
                input_dict = {'char': full_seq}
                logits_dict, _ = model(input_dict, None)
                logits = logits_dict.get('char')
                gen_logits = logits[:, -gen_len:, :]
                log_probs = torch.log_softmax(gen_logits, dim=-1)
                gen_tokens = generated_ids[:, -gen_len:].to(device)
                token_log_probs = log_probs.gather(2, gen_tokens.unsqueeze(-1)).squeeze(-1)
                reward = token_log_probs.mean(dim=-1)
            return reward
        return reward_fn
    
    default_reward_fn = compute_reward_fn(model)
    reward_fn_cache: Dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
        "default": default_reward_fn,
        "logprob": default_reward_fn,
    }
    
    steps = multi_token_steps or [1, 2, 4, 8]
    
    for step in range(1, max_steps + 1):
        if step == 1:
            print(f"[Train] Starting first training step (multi-tokenization)...", flush=True)
        
        # Multi-tokenization: get dict batches
        x_dict, y_dict = get_batch(train_ids, batch_size, device)
        
        if step == 1:
            print(f"[Train] Got multi-tokenization batch:")
            for level, x in x_dict.items():
                print(f"  {level}: x.shape={x.shape}, y.shape={y_dict[level].shape}", flush=True)
        
        total_loss = 0.0
        loss_components = {}
        
        # Multi-token prediction CE loss (ALWAYS ENABLED - permanent feature)
        if grpo_weight < 1.0:
            if step == 1:
                print(f"[Train] Multi-token prediction ENABLED (permanent): steps={steps}", flush=True)
            
            # Multi-tokenization forward pass
            logits_dict, ce_loss = model(x_dict, y_dict, multi_token=True, prediction_steps=steps)
            
            if step == 1:
                print(f"[Train] Forward pass complete: ce_loss={float(ce_loss.item()):.4f}", flush=True)
            ce_val = float(ce_loss.item())
            loss_components["ce_multi"] = ce_val
            loss_components["ce"] = ce_val
            loss_components["multi_token_steps"] = steps
            
            # Extract per-tokenization-level losses if available (for logging)
            # Note: The model combines losses internally, but we can compute them separately for logging
            if hasattr(model, 'tokenization_weights'):
                # Compute individual losses for logging
                with torch.no_grad():
                    for level in ['char', 'subword', 'word']:
                        if level in x_dict and level in y_dict:
                            level_logits = logits_dict.get(level)
                            if level_logits is not None:
                                level_targets = y_dict[level]
                                B, T = level_targets.size()
                                level_loss = F.cross_entropy(
                                    level_logits.view(B * T, -1),
                                    level_targets.view(B * T)
                                )
                                loss_components[f"ce_{level}"] = float(level_loss.item())
            
            ce_loss_scaled = (1.0 - grpo_weight) * ce_loss
            total_loss = total_loss + ce_loss_scaled
        else:
            logits_dict, _ = model(x_dict, None, multi_token=True, prediction_steps=steps)
        
        # GRPO update (if enabled)
        if use_grpo and grpo_trainer is not None and step % grpo_interval == 0:
            metrics_to_use = list(grpo_metrics) if grpo_metrics else []
            if not metrics_to_use:
                metrics_to_use = ["logprob"]
            
            def resolve_reward_fn(metric_name: str) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
                key = metric_name.lower()
                if key in reward_fn_cache:
                    return reward_fn_cache[key]
                if key == "bleu":
                    reward_fn_cache[key] = create_bleu_reward_fn(weight=1.0)
                elif key == "rouge":
                    reward_fn_cache[key] = create_rouge_reward_fn(weight=1.0)
                elif key == "perplexity":
                    reward_fn_cache[key] = create_perplexity_reward_fn(model, weight=-1.0)
                elif key == "length":
                    reward_fn_cache[key] = create_length_reward_fn(target_length=None, weight=1.0)
                elif key == "diversity":
                    reward_fn_cache[key] = create_diversity_reward_fn(weight=1.0)
                elif key == "distinct":
                    reward_fn_cache[key] = create_distinct_n_reward_fn(n=2, weight=1.0)
                else:
                    reward_fn_cache[key] = default_reward_fn
                return reward_fn_cache[key]
            
            # Use character level for GRPO (most granular)
            x_grpo = x_dict.get('char')
            if x_grpo is None:
                x_grpo = list(x_dict.values())[0]  # Fallback to first available
            
            gen_len = int(x_grpo.size(1))
            if grpo_generation_length is not None:
                gen_len = min(gen_len, grpo_generation_length)
            gen_len = max(1, gen_len)
            
            try:
                if hasattr(torch, 'mps') and torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                elif torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                # Generate candidates once
                all_generated, all_logprobs_cur, all_logprobs_ref = grpo_trainer.generate_candidates(
                    x_grpo, generation_length=gen_len
                )
                
                # Compute rewards for all metrics
                all_rewards = {}
                for metric_name in metrics_to_use:
                    reward_fn = resolve_reward_fn(metric_name)
                    B, M, gen_len_gen = all_generated.size()
                    rewards = []
                    
                    for b in range(B):
                        input_b = x_grpo[b:b+1]
                        rewards_b = []
                        for m in range(M):
                            gen_bm = all_generated[b, m].to(x_grpo.device)
                            try:
                                r = reward_fn(input_b, gen_bm.unsqueeze(0))
                                if isinstance(r, torch.Tensor):
                                    r = r.reshape(-1)
                                    if r.numel() > 0:
                                        r = r[0].item()
                                    else:
                                        r = 0.0
                                else:
                                    r = float(r)
                                rewards_b.append(r)
                            except Exception as e:
                                rewards_b.append(0.0)
                        rewards.append(rewards_b)
                    
                    all_rewards[metric_name] = torch.tensor(rewards, device=x_grpo.device, dtype=torch.float32)
                
                # Compute GRPO loss for each metric
                per_metric_weight = grpo_weight / max(1, len(metrics_to_use))
                total_grpo_loss_value = 0.0
                
                for metric_name in metrics_to_use:
                    rewards = all_rewards[metric_name]
                    grpo_loss_tensor, grpo_stats = grpo_trainer.compute_loss_from_candidates(
                        x_grpo, all_generated, all_logprobs_cur, all_logprobs_ref, rewards
                    )
                    
                    total_loss = total_loss + per_metric_weight * grpo_loss_tensor
                    loss_float = float(grpo_loss_tensor.detach().item())
                    loss_components[f"grpo_loss_{metric_name}"] = loss_float
                    for stat_key, stat_val in grpo_stats.items():
                        loss_components[f"grpo_{metric_name}_{stat_key}"] = stat_val
                    total_grpo_loss_value += per_metric_weight * loss_float
                
                loss_components["grpo_loss"] = total_grpo_loss_value
                if metrics_to_use:
                    loss_components["grpo_metrics_active"] = metrics_to_use
                
                if hasattr(torch, 'mps') and torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                elif torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    
            except Exception as e:
                print(f"[Train] GRPO step failed at step {step}: {e}")
                loss_components["grpo_error"] = str(e)
        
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
        
        # Logging to WandB (frequent logging for live curves)
        train_loss = loss_components.get("ce", 0.0)
        if step <= 5 or step % 10 == 0:
            print(f"[Train] Step {step:5d}/{max_steps} | ce={loss_components.get('ce', 0):.4f}", flush=True)
        
        # Log to WandB every log_interval steps (default: every 5 steps for live updates)
        if wandb_run is not None and step % log_interval == 0:
            log_dict = {
                "train/loss": train_loss,
                "train/ce_loss": loss_components.get('ce', 0),
                "train/total_loss": float(total_loss.item()) if isinstance(total_loss, torch.Tensor) else total_loss,
            }
            
            # Multi-token prediction losses
            if 'ce_multi' in loss_components:
                log_dict["train/ce_multi"] = loss_components['ce_multi']
            
            # Per-tokenization-level losses
            for level in ['char', 'subword', 'word']:
                if f'ce_{level}' in loss_components:
                    log_dict[f"train/ce_{level}"] = loss_components[f'ce_{level}']
            
            # GRPO losses and rewards (per metric)
            if any(k.startswith('grpo_') for k in loss_components):
                log_dict["train/grpo_loss"] = loss_components.get('grpo_loss', 0)
                
                # Log per-metric GRPO losses and rewards
                for metric in (grpo_metrics or []):
                    if f'grpo_loss_{metric}' in loss_components:
                        log_dict[f"train/grpo_loss_{metric}"] = loss_components[f'grpo_loss_{metric}']
                    if f'grpo_{metric}_reward_mean' in loss_components:
                        log_dict[f"train/grpo_reward_{metric}"] = loss_components[f'grpo_{metric}_reward_mean']
                    if f'grpo_{metric}_reward_std' in loss_components:
                        log_dict[f"train/grpo_reward_{metric}_std"] = loss_components[f'grpo_{metric}_reward_std']
                    if f'grpo_{metric}_advantage_mean' in loss_components:
                        log_dict[f"train/grpo_advantage_{metric}"] = loss_components[f'grpo_{metric}_advantage_mean']
                    if f'grpo_{metric}_policy_loss' in loss_components:
                        log_dict[f"train/grpo_policy_loss_{metric}"] = loss_components[f'grpo_{metric}_policy_loss']
                    if f'grpo_{metric}_kl_loss' in loss_components:
                        log_dict[f"train/grpo_kl_loss_{metric}"] = loss_components[f'grpo_{metric}_kl_loss']
            
            wandb_run.log(log_dict, step=step)
        
        if eval_cb is not None:
            maybe = eval_cb(step, train_loss, loss_components)
            if maybe is not None:
                log.append(maybe)
            if maybe is None and step % eval_interval == 0:
                print(f"[Train] Training stopped early at step {step}")
                break
    
    return log


@torch.no_grad()
def evaluate(model: nn.Module, get_batch, val_ids, batch_size: int, device: torch.device, 
             iters: int = 50, multi_token_steps: Optional[List[int]] = None) -> float:
    """Evaluate model on validation set."""
    model.eval()
    losses = []
    steps = multi_token_steps or [1, 2, 4, 8]
    
    for _ in range(iters):
        x_dict, y_dict = get_batch(val_ids, batch_size, device)
        _, loss = model(x_dict, y_dict, multi_token=True, prediction_steps=steps)
        losses.append(float(loss.item()))
    return sum(losses) / max(1, len(losses))


def train_run(output_dir: str,
              block_size: int = 128,
              embed_dim: int = 128,
              depth: int = 4,
              num_heads: int = 4,
              dropout: float = 0.1,
              batch_size: int = 16,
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
              # Enhanced KDA options
              kda_ratio: int = 3,
              kda_num_scales: int = 1,
              kda_use_learned_init: bool = True,
              kda_use_residual: bool = True,
              kda_use_adaptive_gates: bool = False,
              # Enhanced MLA options
              mla_use_rope: bool = True,
              mla_sparse_pattern: Optional[str] = "local_global",
              mla_local_window: int = 64,
              mla_global_stride: int = 8,
              # Multi-tokenization options
              use_char_level: bool = True,
              use_subword_level: bool = True,
              use_word_level: bool = True,
              subword_model: str = "gpt2",
              tokenization_weights: Optional[Dict[str, float]] = None,
              device: Optional[torch.device] = None,
              wandb_project: Optional[str] = None,
              wandb_run_name: Optional[str] = None,
              wandb_config: Optional[Dict] = None,
              wandb_log_interval: int = 5) -> Dict[str, float]:  # Log every N steps
    """
    Train Multi-Scale Kimi with all enhanced features.
    """
    if device is None:
        device = get_device()
    
    metrics_list: List[str] = []
    if grpo_metrics is not None:
        if isinstance(grpo_metrics, str):
            metrics_list = [grpo_metrics]
        else:
            metrics_list = [str(m) for m in grpo_metrics if m is not None]
    metrics_list = [m for m in metrics_list if m]
    
    print(f"\n{'='*60}")
    print(f"[Train] Multi-Scale Kimi Training")
    print(f"[Train] Config: block_size={block_size}, embed_dim={embed_dim}, depth={depth}, heads={num_heads}")
    print(f"[Train] Training: batch_size={batch_size}, lr={lr:.2e}, dropout={dropout:.3f}, max_steps={max_steps}")
    print(f"[Train] Device: {device}")
    print(f"[Train] GRPO: enabled={use_grpo}, weight={grpo_weight:.2f}, interval={grpo_interval}, M={grpo_group_M}")
    if use_grpo:
        metrics_display = ", ".join(metrics_list) if metrics_list else "logprob"
        print(f"[Train] GRPO metrics: {metrics_display}")
    steps = multi_token_steps or [1, 2, 4, 8]
    print(f"[Train] Multi-token prediction: ALWAYS ENABLED (permanent) with steps {steps}")
    print(f"[Train] Multi-Tokenization: ENABLED (PERMANENT)")
    print(f"[Train] Levels: char={use_char_level}, subword={use_subword_level}, word={use_word_level}")
    print(f"{'='*60}\n")
    
    os.makedirs(output_dir, exist_ok=True)
    text_all, text_test = load_tiny_shakespeare(os.path.join(output_dir, "data"))
    
    # Initialize multi-tokenizer
    multi_tokenizer = MultiTokenizer(
        text_all + text_test,
        use_char=use_char_level,
        use_subword=use_subword_level,
        use_word=use_word_level,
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
        use_char=use_char_level,
        use_subword=use_subword_level,
        use_word=use_word_level,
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
    muon, adamw = muon_param_groups(model, lr=lr, wd=0.1,
                                    momentum=0.95, nesterov=True,
                                    ns_coeff=(3.4445, -4.775, 2.0315),
                                    eps=1e-7, ns_steps=5,
                                    adjust="match_rms_adamw")
    print(f"[Train] Optimizers: Muon={muon is not None}, AdamW={adamw is not None}")
    
    # Setup GRPO trainer if enabled
    grpo_trainer = None
    reference_model = None
    if use_grpo:
        reference_model = MultiTokenizationKimiTransformer(
            char_vocab_size=multi_tokenizer.char_vocab_size,
            subword_vocab_size=multi_tokenizer.subword_vocab_size,
            word_vocab_size=multi_tokenizer.word_vocab_size,
            block_size=block_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            dropout=dropout,
            kda_ratio=kda_ratio,
            use_char=use_char_level,
            use_subword=use_subword_level,
            use_word=use_word_level,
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
        reference_model.load_state_dict(model.state_dict())
        for p in reference_model.parameters():
            p.requires_grad_(False)
        
        grpo_cfg = GRPOConfig(
            group_M=grpo_group_M,
            beta_kl=grpo_beta_kl,
            max_grad_norm=1.0,
            temperature=1.0,
        )
        grpo_trainer = GRPOTrainerLM(model, reference_model, grpo_cfg, muon, adamw)
        print(f"[Train] GRPO trainer initialized with M={grpo_group_M} candidates per input")
    
    # Initialize WandB if requested
    wandb_run = None
    if wandb_project and WANDB_AVAILABLE:
        wandb_config_dict = {
            "block_size": block_size,
            "embed_dim": embed_dim,
            "depth": depth,
            "num_heads": num_heads,
            "batch_size": batch_size,
            "lr": lr,
            "dropout": dropout,
            "max_steps": max_steps,
            "use_grpo": use_grpo,
            "grpo_weight": grpo_weight,
            "grpo_interval": grpo_interval,
            "grpo_metrics": list(metrics_list) if metrics_list else [],
            "early_stopping_patience": early_stopping_patience,
            "multi_tokenization": True,
            "kda_ratio": kda_ratio,
        }
        if wandb_config:
            wandb_config_dict.update(wandb_config)
        
        wandb_run = wandb.init(
            project=wandb_project,
            name=wandb_run_name,
            config=wandb_config_dict,
            reinit=True,
        )
        print(f"[Train] WandB initialized: {wandb_run.name}")
    elif wandb_project and not WANDB_AVAILABLE:
        print(f"[Train] Warning: WandB requested but not installed. Install with: pip install wandb")
    
    best_val = float("inf")
    steps_since_improvement = 0
    patience = early_stopping_patience if early_stopping_patience is not None else float('inf')
    min_delta = 0.001
    
    def eval_cb(step: int, train_loss: float, loss_components: Dict[str, float]):
        nonlocal best_val, steps_since_improvement
        loss_str = f"ce={loss_components.get('ce', 0):.4f}"
        if any(k.startswith('grpo_') for k in loss_components):
            grpo_loss = loss_components.get('grpo_loss', 0)
            loss_str += f" | grpo={grpo_loss:.4f}"
        
        if step % eval_interval == 0:
            val_loss = evaluate(model, get_batch, val_dict, batch_size, device, iters=50,
                               multi_token_steps=steps)
            is_best = val_loss < (best_val - min_delta)
            if is_best:
                improvement = best_val - val_loss
                best_val = val_loss
                steps_since_improvement = 0
                
                # Save model
                tokenizer_info = {
                    "type": "multi_tokenization",
                    "char_vocab_size": multi_tokenizer.char_vocab_size,
                    "subword_vocab_size": multi_tokenizer.subword_vocab_size,
                    "word_vocab_size": multi_tokenizer.word_vocab_size,
                    "use_char": use_char_level,
                    "use_subword": use_subword_level,
                    "use_word": use_word_level,
                    "subword_model": subword_model,
                }
                
                torch.save({
                    "model": model.state_dict(),
                    "tokenizer": tokenizer_info,
                    "config": {
                        "block_size": block_size,
                        "embed_dim": embed_dim,
                        "depth": depth,
                        "num_heads": num_heads,
                        "kda_ratio": kda_ratio,
                    },
                    "step": step,
                    "val_loss": val_loss,
                }, os.path.join(output_dir, "best.pt"))
                print(f"[Train] Step {step:5d}/{max_steps} | {loss_str} | val_loss={val_loss:.4f} (NEW BEST! ↓{improvement:.4f})")
            else:
                steps_since_improvement += 1
                print(f"[Train] Step {step:5d}/{max_steps} | {loss_str} | val_loss={val_loss:.4f} (best: {best_val:.4f}, no improvement: {steps_since_improvement})")
            
            # Early stopping
            if steps_since_improvement >= patience:
                print(f"\n[Train] Early stopping: No improvement for {patience} evaluations")
                print(f"[Train] Best validation loss: {best_val:.4f}")
                return None
            
            # Log to WandB (comprehensive logging at eval steps)
            if wandb_run:
                log_dict = {
                    "train/loss": train_loss,
                    "val/loss": val_loss,
                    "train/ce_loss": loss_components.get('ce', 0),
                }
                
                # Multi-token prediction losses
                if 'ce_multi' in loss_components:
                    log_dict["train/ce_multi"] = loss_components['ce_multi']
                
                # Per-tokenization-level losses
                for level in ['char', 'subword', 'word']:
                    if f'ce_{level}' in loss_components:
                        log_dict[f"train/ce_{level}"] = loss_components[f'ce_{level}']
                
                # GRPO losses and rewards (per metric)
                if any(k.startswith('grpo_') for k in loss_components):
                    log_dict["train/grpo_loss"] = loss_components.get('grpo_loss', 0)
                    
                    # Log per-metric GRPO losses and rewards
                    metrics_to_log = loss_components.get('grpo_metrics_active', [])
                    for metric in metrics_to_log:
                        if f'grpo_loss_{metric}' in loss_components:
                            log_dict[f"train/grpo_loss_{metric}"] = loss_components[f'grpo_loss_{metric}']
                        if f'grpo_{metric}_reward_mean' in loss_components:
                            log_dict[f"train/grpo_reward_{metric}"] = loss_components[f'grpo_{metric}_reward_mean']
                        if f'grpo_{metric}_reward_std' in loss_components:
                            log_dict[f"train/grpo_reward_{metric}_std"] = loss_components[f'grpo_{metric}_reward_std']
                        if f'grpo_{metric}_advantage_mean' in loss_components:
                            log_dict[f"train/grpo_advantage_{metric}"] = loss_components[f'grpo_{metric}_advantage_mean']
                        if f'grpo_{metric}_policy_loss' in loss_components:
                            log_dict[f"train/grpo_policy_loss_{metric}"] = loss_components[f'grpo_{metric}_policy_loss']
                        if f'grpo_{metric}_kl_loss' in loss_components:
                            log_dict[f"train/grpo_kl_loss_{metric}"] = loss_components[f'grpo_{metric}_kl_loss']
                
                wandb_run.log(log_dict, step=step)
            
            return {
                "step": step,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "loss_components": loss_components.copy()
            }
        elif step % 50 == 0:
            print(f"[Train] Step {step:5d}/{max_steps} | {loss_str}")
            # Note: WandB logging already happens every log_interval steps in train_loop
        return None
    
    log = train_loop(
        model, get_batch, train_dict, batch_size, device,
        muon, adamw, max_steps, eval_cb, eval_interval,
        grpo_trainer, use_grpo, grpo_interval, grpo_weight,
        multi_tokenizer, metrics_list, True,  # use_multi_token always True
        steps, grpo_generation_length,
        use_multi_tokenization=True,  # Always True
        wandb_run=wandb_run,  # Pass wandb_run for frequent logging
        log_interval=wandb_log_interval  # Log to WandB every N steps for live updates
    )
    print(f"\n[Train] Training complete! Best val loss: {best_val:.4f}\n")
    
    if wandb_run:
        wandb_run.summary["best_val_loss"] = best_val
        wandb_run.finish()
    
    return {"best_val": best_val, "final_step": max_steps, "log": log}

