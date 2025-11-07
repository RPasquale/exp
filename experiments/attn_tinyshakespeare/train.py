import os
from typing import Dict, Optional, Callable, List, Sequence, Union

import torch
import torch.nn as nn

try:
    import wandb
    # Check if wandb has the expected API
    if hasattr(wandb, 'init'):
        WANDB_AVAILABLE = True
    else:
        wandb = None
        WANDB_AVAILABLE = False
except (ImportError, AttributeError):
    wandb = None
    WANDB_AVAILABLE = False

from .model import TinyShakespeareTransformer
from .kimi_linear import KimiLinearTransformer
from .data import load_tiny_shakespeare, CharTokenizer, SubwordTokenizer, make_splits
from .grpo_trainer import GRPOTrainerLM, GRPOConfig
from .optim_utils import muon_param_groups
from .reward_metrics import (
    create_bleu_reward_fn, create_rouge_reward_fn, create_perplexity_reward_fn,
    create_length_reward_fn, create_diversity_reward_fn, create_distinct_n_reward_fn,
    create_meteor_reward_fn, create_cider_reward_fn
)
from .judge_critic import GenerativeJudgeCriticSystem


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


def train_loop(model: nn.Module, get_batch, train_ids: torch.Tensor, batch_size: int, device: torch.device,
               muon_opt, adamw_opt, max_steps: int, eval_cb=None, eval_interval: int = 100,
               grpo_trainer: Optional[GRPOTrainerLM] = None,
               use_grpo: bool = False, grpo_interval: int = 5, grpo_weight: float = 0.5,
               tokenizer=None, grpo_metrics: Optional[Sequence[str]] = None,
               use_multi_token: bool = True, multi_token_steps: Optional[List[int]] = None,
               grpo_generation_length: Optional[int] = None,
               use_generative_judge: bool = False, judge_critic_system: Optional[GenerativeJudgeCriticSystem] = None,
               critic_principles: Optional[Sequence[str]] = None, generative_judge_weight: float = 0.3):
    """
    Training loop with optional GRPO updates.
    
    Args:
        grpo_trainer: GRPO trainer instance (if None, only cross-entropy)
        use_grpo: Whether to use GRPO updates
        grpo_interval: Do GRPO update every N steps
        grpo_weight: Weight for GRPO loss when combined (1.0 = only GRPO, 0.0 = only CE)
    """
    model.train()
    log = []
    
    def compute_reward_fn(tokenizer: Union[CharTokenizer, SubwordTokenizer]) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Default reward: mean log-probability of generated tokens."""
        def reward_fn(input_ids: torch.Tensor, generated_ids: torch.Tensor) -> torch.Tensor:
            """
            Simple reward: length-normalized log probability of continuation being coherent.
            In practice, this could be:
            - Quality score from a reward model
            - Task-specific metric
            - Perplexity-based reward
            - Human preference score
            """
            # For now: simple length-normalized reward (can be replaced with better metrics)
            B = input_ids.size(0)
            # Combine input and generated
            full_seq = torch.cat([input_ids, generated_ids], dim=1).to(device)
            gen_len = generated_ids.size(1)
            if gen_len == 0:
                return torch.zeros(B, device=device)
            max_ctx = getattr(model, "block_size", full_seq.size(1))
            if full_seq.size(1) > max_ctx:
                full_seq = full_seq[:, -max_ctx:]
            # Compute log probability under current policy (as proxy for quality)
            with torch.no_grad():
                logits, _ = model(full_seq, None)
                # Use average log probability of generated portion as reward
                gen_logits = logits[:, -gen_len:, :]  # [B, gen_len, V]
                log_probs = torch.log_softmax(gen_logits, dim=-1)
                gen_tokens = generated_ids[:, -gen_len:].to(device)
                token_log_probs = log_probs.gather(2, gen_tokens.unsqueeze(-1)).squeeze(-1)  # [B, gen_len]
                reward = token_log_probs.mean(dim=-1)  # [B]
            return reward
        return reward_fn
    
    default_reward_fn = compute_reward_fn(tokenizer)
    reward_fn_cache: Dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
        "default": default_reward_fn,
        "logprob": default_reward_fn,
    }
    
    for step in range(1, max_steps + 1):
        if step == 1:
            print(f"[Train] Starting first training step...", flush=True)
        x, y = get_batch(train_ids, batch_size, device)
        if step == 1:
            print(f"[Train] Got batch: x.shape={x.shape}, y.shape={y.shape}", flush=True)
            print(f"[Device] Batch device: x={x.device}, y={y.device}, expected={device}", flush=True)
            if x.device.type != device.type:
                print(f"[Device] ERROR: Batch not on {device}! Moving...", flush=True)
                x, y = x.to(device), y.to(device)
        total_loss = 0.0
        loss_components = {}
        
        # Multi-token prediction CE loss (supervised learning on ground truth)
        # This predicts tokens at multiple future positions to learn better sequence representations
        if grpo_weight < 1.0:
            if use_multi_token:
                # Multi-token prediction: predict 1, 2, 4, 8 steps ahead
                steps = multi_token_steps or [1, 2, 4, 8]
                if step == 1:
                    print(f"[Train] Running forward pass with multi-token prediction (steps={steps})...", flush=True)
                logits, ce_loss = model(x, y, multi_token=True, prediction_steps=steps)
                if step == 1:
                    print(f"[Train] Forward pass complete: ce_loss={float(ce_loss.item()):.4f}", flush=True)
                ce_val = float(ce_loss.item())
                loss_components["ce_multi"] = ce_val
                loss_components["ce"] = ce_val
                # Store multi-token steps for logging
                loss_components["multi_token_steps"] = steps
            else:
                # Standard next-token prediction
                logits, ce_loss = model(x, y, multi_token=False)
                loss_components["ce"] = float(ce_loss.item())
            
            ce_loss_scaled = (1.0 - grpo_weight) * ce_loss
            total_loss = total_loss + ce_loss_scaled
        else:
            # Only GRPO, but still need forward pass
            logits, _ = model(x, None)
        
        # GRPO update (reinforcement learning on generations)
        # Uses the SAME sequences as CE loss, but optimizes for reward metrics
        if use_grpo and grpo_trainer is not None and step % grpo_interval == 0:
            metrics_to_use = list(grpo_metrics) if grpo_metrics else []
            if not metrics_to_use:
                metrics_to_use = ["logprob"]

            def resolve_reward_fn(metric_name: str) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
                key = metric_name.lower()
                if key in reward_fn_cache:
                    return reward_fn_cache[key]
                if key == "bleu":
                    reward_fn_cache[key] = create_perplexity_reward_fn(model, weight=-1.0)
                elif key == "rouge":
                    reward_fn_cache[key] = create_perplexity_reward_fn(model, weight=-1.0)
                elif key == "perplexity":
                    reward_fn_cache[key] = create_perplexity_reward_fn(model, weight=-1.0)
                elif key == "length":
                    reward_fn_cache[key] = create_length_reward_fn(target_length=None, weight=1.0)
                elif key == "diversity":
                    reward_fn_cache[key] = create_diversity_reward_fn(weight=1.0)
                elif key == "distinct":
                    reward_fn_cache[key] = create_distinct_n_reward_fn(n=2, weight=1.0)
                else:
                    print(f"[Train] Warning: Unknown GRPO metric '{metric_name}', falling back to logprob reward.")
                    reward_fn_cache[key] = default_reward_fn
                return reward_fn_cache[key]
            
            # Generate continuation equal to current sequence length
            # This ensures GRPO optimizes the same sequence length as multi-token CE
            # The model learns from CE (ground truth) and then optimizes via GRPO (rewards)
            gen_len = int(x.size(1))
            if grpo_generation_length is not None:
                gen_len = min(gen_len, grpo_generation_length)
            gen_len = max(1, gen_len)
            if step % (grpo_interval * 10) == 0:  # Print every 10 GRPO steps
                print(f"[Train] Step {step}: Running GRPO with gen_len={gen_len} across metrics {metrics_to_use}", flush=True)
            
            # Initialize GRPO tracking variables (fixes UnboundLocalError)
            per_metric_weight = grpo_weight / max(1, len(metrics_to_use)) if metrics_to_use else 0.0
            total_grpo_loss_value = 0.0
            aggregated_reward_mean = 0.0
            aggregated_reward_std = 0.0
            tracked_rewards = 0

            # MEMORY OPTIMIZATION: Generate candidates ONCE, compute all metrics on same generations
            try:
                # Clear cache before GRPO
                if hasattr(torch, 'mps') and torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                elif torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                # Generate candidates once (this is the expensive part)
                all_generated, all_logprobs_cur, all_logprobs_ref = grpo_trainer.generate_candidates(
                    x, generation_length=gen_len
                )
                
                # Compute rewards for all metrics on the same generations
                all_rewards = {}  # metric_name -> [B, M] tensor
                for metric_name in metrics_to_use:
                    reward_fn = resolve_reward_fn(metric_name)
                    B, M, gen_len_gen = all_generated.size()
                    rewards = []
                    
                    for b in range(B):
                        input_b = x[b:b+1]  # Already on device
                        rewards_b = []
                        for m in range(M):
                            gen_bm = all_generated[b, m].to(x.device)  # Move to device for reward computation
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
                                print(f"[Train] Reward computation failed for metric '{metric_name}': {e}")
                                rewards_b.append(0.0)
                        rewards.append(rewards_b)
                    
                    all_rewards[metric_name] = torch.tensor(rewards, device=x.device, dtype=torch.float32)
                
                # Compute GRPO loss for each metric (cheap - just tensor ops)
                for metric_name in metrics_to_use:
                    rewards = all_rewards[metric_name]
                    grpo_loss_tensor, grpo_stats = grpo_trainer.compute_loss_from_candidates(
                        x, all_generated, all_logprobs_cur, all_logprobs_ref, rewards
                    )
                    
                    total_loss = total_loss + per_metric_weight * grpo_loss_tensor
                    loss_float = float(grpo_loss_tensor.detach().item())
                    loss_components[f"grpo_loss_{metric_name}"] = loss_float
                    for stat_key, stat_val in grpo_stats.items():
                        loss_components[f"grpo_{metric_name}_{stat_key}"] = stat_val
                    total_grpo_loss_value += per_metric_weight * loss_float
                    if "reward_mean" in grpo_stats:
                        aggregated_reward_mean += per_metric_weight * grpo_stats["reward_mean"]
                    if "reward_std" in grpo_stats:
                        aggregated_reward_std += per_metric_weight * grpo_stats["reward_std"]
                    tracked_rewards += 1
                
                # GENERATIVE JUDGE-CRITIC PIPELINE
                # After standard GRPO, we add the judge-critic iterative refinement
                if use_generative_judge and judge_critic_system is not None:
                    try:
                        # Use the best rewards to select which metric to use for judge
                        best_metric = metrics_to_use[0] if metrics_to_use else "logprob"
                        if best_metric in all_rewards:
                            best_rewards = all_rewards[best_metric]
                        elif len(all_rewards) > 0:
                            best_rewards = list(all_rewards.values())[0]
                        else:
                            # Fallback: use default rewards from logprobs
                            B, M = all_generated.size(0), all_generated.size(1)
                            best_rewards = torch.ones(B, M, device=x.device, dtype=torch.float32) * 0.5
                    
                        # Process through judge-critic system
                        judge_results = judge_critic_system.process_candidates(
                            x, all_generated, best_rewards
                        )
                        
                        # Extract components
                        judgement = judge_results["judgement"]
                        judgement_reward = judge_results["judgement_reward"]
                        critiques = judge_results["critiques"]
                        cot_text = judge_results["cot_text"]
                        final_generated = judge_results["final_generated"]  # [B, T_gen]
                        
                        # Compute critic-based rewards for policy gradient update
                        # Each critique provides a reward signal
                        B, M = all_generated.size(0), all_generated.size(1)
                        critic_rewards = torch.zeros(B, M, device=x.device, dtype=torch.float32)
                        
                        for b in range(min(B, 1)):  # Process first batch item for efficiency
                            # Get critiques for best candidate
                            critique_scores = [score for _, (_, score) in critiques.items()]
                            avg_critique_score = sum(critique_scores) / len(critique_scores) if critique_scores else 0.0
                            
                            # Apply critique-based rewards to all candidates
                            # Candidates similar to final_generated get higher reward
                            for m in range(M):
                                candidate = all_generated[b, m].to(x.device)
                                # Simple similarity: use model's logprob of candidate
                                # In practice, could use more sophisticated similarity metrics
                                with torch.no_grad():
                                    full_seq = torch.cat([x[b:b+1], candidate.unsqueeze(0)], dim=1)
                                    max_ctx = getattr(model, "block_size", full_seq.size(1))
                                    if full_seq.size(1) > max_ctx:
                                        full_seq = full_seq[:, -max_ctx:]
                                    logits, _ = model(full_seq, None)
                                    log_probs = torch.log_softmax(logits[:, -candidate.size(0):, :], dim=-1)
                                    candidate_logprob = log_probs.mean().item()
                                
                                # Combine critique score with candidate quality
                                critic_reward = avg_critique_score * 0.5 + candidate_logprob * 0.5
                                critic_rewards[b, m] = critic_reward
                        
                        # Replicate first batch item rewards to all if batch size > 1
                        if B > 1:
                            for b in range(1, B):
                                critic_rewards[b] = critic_rewards[0]
                        
                        # Compute GRPO loss with critic rewards
                        critic_grpo_loss, critic_stats = grpo_trainer.compute_loss_from_candidates(
                            x, all_generated, all_logprobs_cur, all_logprobs_ref, critic_rewards
                        )
                        
                        # Add critic-based GRPO loss
                        total_loss = total_loss + generative_judge_weight * critic_grpo_loss
                        loss_components["judge_critic_grpo_loss"] = float(critic_grpo_loss.detach().item())
                        loss_components["judgement_reward"] = judgement_reward
                        loss_components["num_critiques"] = len(critiques)
                        
                        # Log critique scores
                        for principle, (critique_text, critique_score) in critiques.items():
                            loss_components[f"critique_{principle}_score"] = critique_score
                        
                        if step % (grpo_interval * 5) == 0:  # Print occasionally
                            print(f"[Judge-Critic] Step {step}: Judgement reward={judgement_reward:.4f}, "
                                  f"Critiques={len(critiques)}, CoT length={len(cot_text)}")
                    
                    except Exception as e:
                        print(f"[Train] Judge-Critic step failed at step {step}: {e}")
                        import traceback
                        traceback.print_exc()
                        loss_components["judge_critic_error"] = str(e)
                
                # Clear cache after GRPO
                if hasattr(torch, 'mps') and torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                elif torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    
            except Exception as e:
                print(f"[Train] GRPO step failed at step {step}: {e}")
                loss_components["grpo_error"] = str(e)
            
            if metrics_to_use:
                loss_components["grpo_metrics_active"] = metrics_to_use
                loss_components["grpo_loss"] = total_grpo_loss_value
            if tracked_rewards > 0:
                loss_components["grpo_reward_mean"] = aggregated_reward_mean
                loss_components["grpo_reward_std"] = aggregated_reward_std
        
        # Backward pass (if we have any loss)
        if total_loss != 0.0:
            if step == 1:
                print(f"[Train] Running backward pass...", flush=True)
            if muon_opt is not None:
                muon_opt.zero_grad(set_to_none=True)
            if adamw_opt is not None:
                adamw_opt.zero_grad(set_to_none=True)
            
            total_loss.backward()
            if step == 1:
                print(f"[Train] Backward complete, clipping gradients...", flush=True)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            if muon_opt is not None:
                muon_opt.step()
            if adamw_opt is not None:
                adamw_opt.step()
            if step == 1:
                print(f"[Train] Optimizer step complete!", flush=True)
        
        # Logging
        train_loss = loss_components.get("ce", 0.0)
        if step <= 5 or step % 10 == 0:
            print(f"[Train] Step {step:5d}/{max_steps} | ce={loss_components.get('ce', 0):.4f}", flush=True)
        if eval_cb is not None:
            maybe = eval_cb(step, train_loss, loss_components)
            if maybe is not None:
                log.append(maybe)
            # Check if early stopping was triggered (callback returned None to signal stop)
            if maybe is None and step % eval_interval == 0:
                print(f"[Train] Training stopped early at step {step}")
                break
    
    return log


@torch.no_grad()
def evaluate(model: nn.Module, get_batch, val_ids: torch.Tensor, batch_size: int, device: torch.device, iters: int = 50) -> float:
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = get_batch(val_ids, batch_size, device)
        _, loss = model(x, y)
        losses.append(float(loss.item()))
    return sum(losses) / max(1, len(losses))


def setup_optimizers(model: nn.Module, lr: float, weight_decay: float = 0.1):
    muon, adamw = muon_param_groups(model, lr=lr, wd=weight_decay,
                                    momentum=0.95, nesterov=True,
                                    ns_coeff=(3.4445, -4.775, 2.0315),
                                    eps=1e-7, ns_steps=5,
                                    adjust="match_rms_adamw")
    return muon, adamw


def train_run(output_dir: str,
              block_size: int = 256,
              embed_dim: int = 256,
              depth: int = 6,
              num_heads: int = 8,
              dropout: float = 0.1,
              batch_size: int = 64,
              lr: float = 3e-4,
              max_steps: int = 1000,
              eval_interval: int = 100,
              early_stopping_patience: Optional[int] = None,  # None = no early stopping, int = patience in evaluations
              use_grpo: bool = False,
              grpo_weight: float = 0.3,
              grpo_interval: int = 5,
              grpo_group_M: int = 4,
              grpo_beta_kl: float = 0.05,
              grpo_generation_length: Optional[int] = None,
              grpo_metrics: Optional[Union[str, Sequence[str]]] = None,
              use_multi_token: bool = True,  # Enable multi-token prediction for CE
              multi_token_steps: Optional[List[int]] = None,  # [1, 2, 4, 8] for multi-token prediction
              use_kimi_linear: bool = False,  # Use Kimi Linear architecture instead of standard attention
              kda_ratio: int = 3,  # KDA:MLA ratio (default 3:1)
              use_subword_tokenization: bool = False,  # Use subword tokenization instead of character-level
              subword_model: str = "gpt2",  # tiktoken model: "gpt2", "cl100k_base", "p50k_base"
              device: Optional[torch.device] = None,
              wandb_project: Optional[str] = None,
              wandb_run_name: Optional[str] = None,
              wandb_config: Optional[Dict] = None,
              use_generative_judge: bool = False,  # Enable generative judge-critic system
              critic_principles: Optional[Sequence[str]] = None,  # Principles for critic (default: coherence, creativity, structure, relevance, quality)
              generative_judge_weight: float = 0.3) -> Dict[str, float]:
    if device is None:
        device = get_device()
    else:
        print(f"[Device] Using provided device: {device}")
    
    # Ensure model and tensors are on MPS if available
    if torch.backends.mps.is_available() and device.type != "mps":
        print(f"[Device] WARNING: MPS available but using {device}. Switching to MPS...")
        device = torch.device("mps")
    
    metrics_list: List[str] = []
    if grpo_metrics is not None:
        if isinstance(grpo_metrics, str):
            metrics_list = [grpo_metrics]
        else:
            metrics_list = [str(m) for m in grpo_metrics if m is not None]
    metrics_list = [m for m in metrics_list if m]
    
    print(f"\n{'='*60}")
    print(f"[Train] Starting training run")
    print(f"[Train] Config: block_size={block_size}, embed_dim={embed_dim}, depth={depth}, heads={num_heads}")
    print(f"[Train] Architecture: {'Kimi Linear (KDA)' if use_kimi_linear else 'Standard Transformer'}")
    if use_kimi_linear:
        print(f"[Train] KDA:MLA ratio: {kda_ratio}:1")
    print(f"[Train] Training: batch_size={batch_size}, lr={lr:.2e}, dropout={dropout:.3f}, max_steps={max_steps}")
    print(f"[Train] Device: {device}")
    print(f"[Train] GRPO: enabled={use_grpo}, weight={grpo_weight:.2f}, interval={grpo_interval}, M={grpo_group_M}")
    if use_grpo:
        metrics_display = ", ".join(metrics_list) if metrics_list else "logprob"
        print(f"[Train] GRPO metrics: {metrics_display}")
        if grpo_generation_length is not None:
            print(f"[Train] GRPO generation length cap: {grpo_generation_length}")
    if use_generative_judge:
        principles_display = ", ".join(critic_principles) if critic_principles else "default"
        print(f"[Train] Generative Judge-Critic: enabled with principles {principles_display}, weight={generative_judge_weight:.2f}")
    if use_multi_token:
        steps = multi_token_steps or [1, 2, 4, 8]
        print(f"[Train] Multi-token prediction: enabled with steps {steps}")
    print(f"[Train] Tokenization: {'Subword (BPE)' if use_subword_tokenization else 'Character-level'}")
    print(f"{'='*60}\n")
    
    os.makedirs(output_dir, exist_ok=True)
    text_all, text_test = load_tiny_shakespeare(os.path.join(output_dir, "data"))
    
    # Choose tokenizer based on mode
    if use_subword_tokenization:
        tokenizer = SubwordTokenizer(model=subword_model)
        print(f"[Train] Using subword tokenization (model: {subword_model})")
    else:
        tokenizer = CharTokenizer(text_all + text_test)
        print(f"[Train] Using character-level tokenization")
    
    print(f"[Train] Vocabulary size: {tokenizer.vocab_size}")
    
    encoded_all = tokenizer.encode(text_all)
    train_ids, val_ids, get_batch = make_splits(encoded_all, block_size)
    print(f"[Train] Train tokens: {len(train_ids):,}, Val tokens: {len(val_ids):,}")
    # Note: get_batch will move batches to device, so we keep IDs on CPU to save memory
    if torch.backends.mps.is_available() and device.type == "mps":
        print(f"[Device] Data IDs on CPU (will be moved to {device} per batch)")

    if use_kimi_linear:
        model = KimiLinearTransformer(
            vocab_size=tokenizer.vocab_size,
            block_size=block_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            dropout=dropout,
            kda_ratio=kda_ratio,
        ).to(device)
        # Verify model is on MPS
        actual_device = next(model.parameters()).device
        if actual_device.type != device.type:
            print(f"[Device] WARNING: Model on {actual_device}, expected {device}")
        else:
            print(f"[Device] Model verified on {actual_device}")
    else:
        model = TinyShakespeareTransformer(
            vocab_size=tokenizer.vocab_size,
            block_size=block_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            dropout=dropout,
        ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Train] Model parameters: {n_params:,} ({n_params/1e6:.2f}M)")

    muon, adamw = setup_optimizers(model, lr=lr, weight_decay=0.1)
    print(f"[Train] Optimizers: Muon={muon is not None}, AdamW={adamw is not None}")
    
    # Setup GRPO trainer if enabled
    grpo_trainer = None
    reference_model = None
    if use_grpo:
        # Create a frozen reference copy of the policy
        if use_kimi_linear:
            reference_model = KimiLinearTransformer(
                vocab_size=tokenizer.vocab_size,
                block_size=block_size,
                embed_dim=embed_dim,
                depth=depth,
                num_heads=num_heads,
                dropout=dropout,
                kda_ratio=kda_ratio,
            ).to(device)
        else:
            reference_model = TinyShakespeareTransformer(
                vocab_size=tokenizer.vocab_size,
                block_size=block_size,
                embed_dim=embed_dim,
                depth=depth,
                num_heads=num_heads,
                dropout=dropout,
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
    
    # Setup judge-critic system if enabled
    judge_critic_system = None
    if use_generative_judge:
        judge_critic_system = GenerativeJudgeCriticSystem(
            model, tokenizer, device, 
            principles=list(critic_principles) if critic_principles else None
        )
        print(f"[Train] Judge-Critic system initialized")
    
    print(f"[Train] Starting training loop...\n")
    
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
            "use_kimi_linear": use_kimi_linear,
            "kda_ratio": kda_ratio,
            "use_grpo": use_grpo,
            "grpo_weight": grpo_weight,
            "grpo_interval": grpo_interval,
            "grpo_metrics": list(metrics_list) if metrics_list else [],
            "use_multi_token": use_multi_token,
            "early_stopping_patience": early_stopping_patience,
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
    min_delta = 0.001  # Minimum improvement to count as better
    
    def eval_cb(step: int, train_loss: float, loss_components: Dict[str, float]):
        nonlocal best_val, steps_since_improvement
        loss_str = f"ce={loss_components.get('ce', 0):.4f}"
        if any(k.startswith('grpo_') for k in loss_components):
            grpo_loss = loss_components.get('grpo_loss', 0)
            grpo_rew = loss_components.get('grpo_reward_mean', 0)
            grpo_rew_std = loss_components.get('grpo_reward_std', 0)
            loss_str += f" | grpo={grpo_loss:.4f} | reward={grpo_rew:.4f}±{grpo_rew_std:.4f}"
        
        if step % eval_interval == 0:
            val_loss = evaluate(model, get_batch, val_ids, batch_size, device, iters=50)
            is_best = val_loss < (best_val - min_delta)
            if is_best:
                improvement = best_val - val_loss
                best_val = val_loss
                steps_since_improvement = 0
                # Save tokenizer info based on type
                tokenizer_info = {}
                if hasattr(tokenizer, "stoi") and tokenizer.stoi is not None:
                    # Character tokenizer
                    tokenizer_info = {"stoi": tokenizer.stoi, "itos": tokenizer.itos, "type": "char"}
                else:
                    # Subword tokenizer
                    tokenizer_info = {"model": tokenizer.model, "vocab_size": tokenizer.vocab_size, "type": "subword"}
                
                torch.save({
                    "model": model.state_dict(),
                    "tokenizer": tokenizer_info,
                    "config": {"block_size": block_size, "embed_dim": embed_dim, "depth": depth, "num_heads": num_heads},
                    "step": step,
                    "val_loss": val_loss,
                }, os.path.join(output_dir, "best.pt"))
                print(f"[Train] Step {step:5d}/{max_steps} | {loss_str} | val_loss={val_loss:.4f} (NEW BEST! -{improvement:.4f})")
            else:
                steps_since_improvement += 1
                print(f"[Train] Step {step:5d}/{max_steps} | {loss_str} | val_loss={val_loss:.4f} (best: {best_val:.4f}, no improvement: {steps_since_improvement})")
            
            # Early stopping check
            if steps_since_improvement >= patience:
                print(f"\n[Train] Early stopping: No improvement for {patience} evaluations")
                print(f"[Train] Best validation loss: {best_val:.4f} at step {step - patience * eval_interval}")
                return None  # Signal to stop training
            
            # Log to WandB
            if wandb_run:
                log_dict = {
                    "train/loss": train_loss,
                    "val/loss": val_loss,
                    "train/ce_loss": loss_components.get('ce', 0),
                }
                # Log multi-token CE if available
                if 'ce_multi' in loss_components:
                    log_dict["train/ce_multi"] = loss_components['ce_multi']
                # Log GRPO metrics
                if any(k.startswith('grpo_') for k in loss_components):
                    log_dict["train/grpo_loss"] = loss_components.get('grpo_loss', 0)
                    log_dict["train/grpo_reward_mean"] = loss_components.get('grpo_reward_mean', 0)
                    # Log per-metric rewards
                    for metric in metrics_list or []:
                        if f'grpo_reward_{metric}' in loss_components:
                            log_dict[f"train/grpo_reward_{metric}"] = loss_components[f'grpo_reward_{metric}']
                        if f'grpo_loss_{metric}' in loss_components:
                            log_dict[f"train/grpo_loss_{metric}"] = loss_components[f'grpo_loss_{metric}']
                wandb_run.log(log_dict, step=step)
            
            # Return comprehensive metrics dict for enhanced plotting
            return {
                "step": step,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "loss_components": loss_components.copy()
            }
        elif step % 50 == 0:
            print(f"[Train] Step {step:5d}/{max_steps} | {loss_str}")
            # Log to WandB even for non-eval steps
            if wandb_run:
                log_dict = {
                    "train/loss": train_loss,
                    "train/ce_loss": loss_components.get('ce', 0),
                }
                if 'ce_multi' in loss_components:
                    log_dict["train/ce_multi"] = loss_components['ce_multi']
                wandb_run.log(log_dict, step=step)
        return None

    log = train_loop(
        model, get_batch, train_ids, batch_size, device, muon, adamw, max_steps=max_steps,
        eval_cb=eval_cb, eval_interval=eval_interval, grpo_trainer=grpo_trainer, use_grpo=use_grpo,
        grpo_interval=grpo_interval, grpo_weight=grpo_weight, tokenizer=tokenizer,
        grpo_metrics=metrics_list, use_multi_token=use_multi_token,
        multi_token_steps=multi_token_steps, grpo_generation_length=grpo_generation_length,
        use_generative_judge=use_generative_judge, judge_critic_system=judge_critic_system,
        critic_principles=critic_principles, generative_judge_weight=generative_judge_weight
    )
    print(f"\n[Train] Training complete! Best val loss: {best_val:.4f}\n")
    
    # Finish WandB run
    if wandb_run:
        wandb_run.summary["best_val_loss"] = best_val
        wandb_run.finish()
    
    # Convert log to old format for backward compatibility if needed
    # But keep enhanced format if available
    return {"best_val": best_val, "final_step": max_steps, "log": log}
