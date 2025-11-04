"""
GRPO (Group Relative Policy Optimization) Trainer for Language Models

How GRPO Works:
==============
GRPO is a policy gradient method that combines:
1. Group-relative advantages: For each state/context, sample M candidate actions/sequences
2. Normalize rewards within each group (z-score per state): A = (r - mean(r)) / std(r)
3. Policy gradient: L_policy = -E[A * log π(a|s)] 
4. KL regularization: L_kl = beta * KL(π_θ || π_ref) to prevent drift from a frozen reference

For Language Modeling:
- States = input sequences [B, T_in]
- Actions = generated continuation sequences [B, T_out] 
- For each input, sample M continuation candidates
- Reward each candidate (e.g., quality, coherence, task-specific metric)
- Compute group-normalized advantages and update policy
- Combine with cross-entropy loss on ground-truth next tokens

This enables:
- Online learning from generated outputs
- Combining supervised (CE) and reinforcement (GRPO) learning
- Stable training via group normalization (no baseline needed)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Callable, Tuple
from dataclasses import dataclass


@dataclass
class GRPOConfig:
    group_M: int = 4              # Number of candidate generations per input
    beta_kl: float = 0.05         # KL penalty weight to reference policy
    max_grad_norm: float = 1.0
    temperature: float = 1.0      # Sampling temperature
    top_k: Optional[int] = None   # Top-k sampling
    top_p: Optional[float] = None # Nucleus sampling
    micro_batch_size: Optional[int] = None  # Process candidates in micro-batches to save memory


class GRPOTrainerLM:
    """
    GRPO trainer for language models that generates continuation sequences
    and applies policy gradient updates based on rewards.
    """
    def __init__(self, policy: nn.Module, reference: nn.Module, cfg: GRPOConfig,
                 muon_opt: Optional[torch.optim.Optimizer],
                 adamw_opt: Optional[torch.optim.Optimizer]):
        self.policy = policy
        self.reference = reference
        # Freeze reference policy
        for p in self.reference.parameters():
            p.requires_grad_(False)
        self.cfg = cfg
        self.muon_opt = muon_opt
        self.adamw_opt = adamw_opt

    def sample_sequence(self, logits: torch.Tensor, temperature: float = 1.0,
                       top_k: Optional[int] = None, top_p: Optional[float] = None) -> torch.Tensor:
        """
        Sample from logits with optional top-k or top-p (nucleus) sampling.
        logits: [B, T, V]
        Returns: [B, T] token indices
        """
        B, T, V = logits.shape
        logits = logits / temperature
        probs = F.softmax(logits, dim=-1)
        
        # Apply top-k filtering
        if top_k is not None:
            topk_probs, topk_indices = torch.topk(probs, k=min(top_k, V), dim=-1)
            probs = torch.zeros_like(probs)
            probs.scatter_(-1, topk_indices, topk_probs)
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-10)
        
        # Apply top-p (nucleus) filtering
        if top_p is not None and top_p < 1.0:
            sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
            cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
            mask = cumsum_probs <= top_p
            mask = torch.cat([torch.ones_like(mask[..., :1]), mask[..., :-1]], dim=-1)
            sorted_probs = sorted_probs * mask
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-10)
            probs = torch.zeros_like(probs)
            probs.scatter_(-1, sorted_indices, sorted_probs)
        
        # Sample
        dist = torch.distributions.Categorical(probs)
        return dist.sample()

    def generate_candidates(self, input_ids: torch.Tensor, generation_length: Optional[int] = None):
        """
        Generate M candidate continuations for each input.
        Returns: (all_generated, all_logprobs_cur, all_logprobs_ref)
        """
        B, T_in = input_ids.size()
        M = self.cfg.group_M
        gen_len = int(generation_length) if generation_length is not None else int(T_in)
        gen_len = max(1, gen_len)
        max_total_len = self.policy.block_size if hasattr(self.policy, 'block_size') else 256
        
        self.policy.eval()
        with torch.no_grad():
            logits_ref, _ = self.reference(input_ids, None)
        self.policy.train()
        
        all_generated = []
        all_logprobs_cur = []
        all_logprobs_ref = []
        
        if M > 2 or gen_len > 10:
            print(f"[GRPO] Generating {M} candidates of length {gen_len}...", flush=True)
        
        if hasattr(torch, 'mps') and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        for i in range(M):
            generated = []
            logprobs_cur_batch = []
            logprobs_ref_batch = []
            current = input_ids.clone()
            
            # MEMORY OPTIMIZATION: Clear intermediates periodically during generation
            for t in range(gen_len):
                if current.size(1) >= max_total_len:
                    keep_len = max_total_len - 1
                    current = current[:, -keep_len:]
                
                # Use torch.no_grad for reference to save memory
                with torch.no_grad():
                    logits_ref_step, _ = self.reference(current, None)
                
                # Policy forward - we need gradients for logprobs, but can be memory efficient
                logits_cur, _ = self.policy(current, None)
                
                next_logits_cur = logits_cur[:, -1, :]
                next_logits_ref = logits_ref_step[:, -1, :]
                
                next_token = self.sample_sequence(
                    next_logits_cur.unsqueeze(1),
                    self.cfg.temperature,
                    self.cfg.top_k,
                    self.cfg.top_p
                ).squeeze(1)
                
                # Only compute logprobs for the selected token to save memory
                logprobs_cur_step = F.log_softmax(next_logits_cur, dim=-1)
                logprobs_ref_step = F.log_softmax(next_logits_ref, dim=-1)
                logprob_cur = logprobs_cur_step.gather(1, next_token.unsqueeze(1)).squeeze(1)
                logprob_ref = logprobs_ref_step.gather(1, next_token.unsqueeze(1)).squeeze(1)
                
                # Keep on GPU for now, we'll move to CPU after stacking
                generated.append(next_token)
                logprobs_cur_batch.append(logprob_cur)
                logprobs_ref_batch.append(logprob_ref)
                
                # Clear intermediate tensors
                del logits_cur, logits_ref_step, logprobs_cur_step, logprobs_ref_step
                
                if current.size(1) < max_total_len:
                    current = torch.cat([current, next_token.unsqueeze(1)], dim=1)
                else:
                    current = torch.cat([current[:, 1:], next_token.unsqueeze(1)], dim=1)
                
                # Clear cache every few steps during generation
                if t % 8 == 0:
                    if hasattr(torch, 'mps') and torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                    elif torch.cuda.is_available():
                        torch.cuda.empty_cache()
            
            # Stack on device, then move to CPU to save VRAM
            generated_tokens = torch.stack(generated, dim=1)  # [B, gen_len]
            logprobs_cur_tokens = torch.stack(logprobs_cur_batch, dim=1)  # [B, gen_len]
            logprobs_ref_tokens = torch.stack(logprobs_ref_batch, dim=1)  # [B, gen_len]
            
            # Store on CPU immediately to free VRAM
            all_generated.append(generated_tokens.detach().cpu())
            all_logprobs_cur.append(logprobs_cur_tokens.detach().cpu())
            all_logprobs_ref.append(logprobs_ref_tokens.detach().cpu())
            
            # Clear GPU tensors and intermediate state
            del generated_tokens, logprobs_cur_tokens, logprobs_ref_tokens
            del current, generated, logprobs_cur_batch, logprobs_ref_batch
            
            if hasattr(torch, 'mps') and torch.backends.mps.is_available():
                torch.mps.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # Stack on CPU, only move to device when needed for computation
        all_generated = torch.stack(all_generated, dim=1)  # Already on CPU
        all_logprobs_cur = torch.stack(all_logprobs_cur, dim=1)  # Already on CPU
        all_logprobs_ref = torch.stack(all_logprobs_ref, dim=1)  # Already on CPU
        
        # Move to device only when needed (will be moved in compute_loss_from_candidates)
        return all_generated, all_logprobs_cur, all_logprobs_ref

    def compute_loss_from_candidates(self, input_ids: torch.Tensor, all_generated: torch.Tensor,
                                     all_logprobs_cur: torch.Tensor, all_logprobs_ref: torch.Tensor,
                                     rewards: torch.Tensor):
        """
        Compute GRPO loss from pre-generated candidates and rewards.
        """
        # Move to device only when needed for computation
        device = input_ids.device
        all_generated = all_generated.to(device)
        all_logprobs_cur = all_logprobs_cur.to(device).requires_grad_(True)  # Need gradients for policy gradient
        all_logprobs_ref = all_logprobs_ref.to(device)
        
        B, M, gen_len = all_generated.size()
        
        # Group-normalized advantages: normalize rewards within each input's group
        rewards = rewards.view(B, M)  # [B, M]
        rewards_mean = rewards.mean(dim=1, keepdim=True)  # [B, 1]
        rewards_std = rewards.std(dim=1, keepdim=True).clamp_min(1e-6)  # [B, 1]
        advantages = (rewards - rewards_mean) / rewards_std  # [B, M]
        
        # Policy gradient: -E[A * log π(a|s)]
        avg_logprobs_cur = all_logprobs_cur.mean(dim=2)  # [B, M] - average logprob per sequence
        policy_loss = -(advantages * avg_logprobs_cur).mean()
        
        # KL regularization: KL(π_θ || π_ref)
        avg_logprobs_ref = all_logprobs_ref.mean(dim=2)  # [B, M]
        kl_div = (all_logprobs_cur - all_logprobs_ref).mean(dim=2).mean(dim=1).mean()  # Approximate KL
        kl_loss = self.cfg.beta_kl * kl_div
        
        total_loss = policy_loss + kl_loss
        
        stats = {
            "reward_mean": float(rewards.mean().item()),
            "reward_std": float(rewards.std().item()),
            "advantage_mean": float(advantages.mean().item()),
            "policy_loss": float(policy_loss.item()),
            "kl_loss": float(kl_loss.item()),
        }
        
        return total_loss, stats

    def step(self, input_ids: torch.Tensor, rewards_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
             generation_length: Optional[int] = None):
        """
        GRPO step for language modeling.
        
        Args:
            input_ids: [B, T_in] input sequences (contexts)
            rewards_fn: Function that takes (input_ids, generated_ids) and returns [B] rewards
                       Can be async/computed in parallel
            generation_length: Length of continuation to generate (defaults to input length)
        
        Returns:
            Tuple[Tensor, Dict[str, float]]: (loss tensor, stats)
        """
        B, T_in = input_ids.size()
        M = self.cfg.group_M
        # Generate a continuation equal to the input sequence length by default
        gen_len = int(generation_length) if generation_length is not None else int(T_in)
        gen_len = max(1, gen_len)  # Ensure at least 1 token
        
        # Context management via sliding window against model block_size
        max_total_len = self.policy.block_size if hasattr(self.policy, 'block_size') else 256
        
        self.policy.eval()  # Use eval mode for consistent generation
        with torch.no_grad():
            # Get reference policy logits for KL estimation
            logits_ref, _ = self.reference(input_ids, None)
        
        self.policy.train()
        
        # Generate M candidate continuations for each input
        # Strategy: for each input, autoregressively sample M sequences
        # MEMORY OPTIMIZATION: Process in micro-batches to reduce peak memory
        all_generated = []  # List of [B, gen_len] tensors
        all_logprobs_cur = []  # List of [B, gen_len] tensors
        all_logprobs_ref = []  # List of [B, gen_len] tensors
        
        # Log progress for long operations
        if M > 2 or gen_len > 10:
            print(f"[GRPO] Generating {M} candidates of length {gen_len}...", flush=True)
        
        # Clear cache before generation
        if hasattr(torch, 'mps') and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        for i in range(M):
            generated = []
            logprobs_cur_batch = []
            logprobs_ref_batch = []
            
            # Autoregressive generation
            current = input_ids.clone()  # Clone to avoid modifying original
            
            for t in range(gen_len):
                # Truncate if we're about to exceed block_size
                if current.size(1) >= max_total_len:
                    # Keep only the last (block_size - 1) tokens to make room for next token
                    keep_len = max_total_len - 1
                    current = current[:, -keep_len:]
                
                # Use torch.no_grad for reference to speed up and save memory
                with torch.no_grad():
                    logits_ref_step, _ = self.reference(current, None)
                
                # Policy forward needs gradients for logprobs, but we can disable some optimizations
                logits_cur, _ = self.policy(current, None)  # [B, T, V]
                
                # Get next token logits (last position)
                next_logits_cur = logits_cur[:, -1, :]  # [B, V]
                next_logits_ref = logits_ref_step[:, -1, :]
                
                # Sample next token
                next_token = self.sample_sequence(
                    next_logits_cur.unsqueeze(1),
                    self.cfg.temperature,
                    self.cfg.top_k,
                    self.cfg.top_p
                ).squeeze(1)  # [B]
                
                # Compute log probabilities
                logprobs_cur_step = F.log_softmax(next_logits_cur, dim=-1)
                logprobs_ref_step = F.log_softmax(next_logits_ref, dim=-1)
                logprob_cur = logprobs_cur_step.gather(1, next_token.unsqueeze(1)).squeeze(1)
                logprob_ref = logprobs_ref_step.gather(1, next_token.unsqueeze(1)).squeeze(1)
                
                generated.append(next_token)
                logprobs_cur_batch.append(logprob_cur)
                logprobs_ref_batch.append(logprob_ref)
                
                # Append to current sequence for next step (but don't exceed block_size)
                if current.size(1) < max_total_len:
                    current = torch.cat([current, next_token.unsqueeze(1)], dim=1)
                else:
                    # Shift window: remove first token, add new one
                    current = torch.cat([current[:, 1:], next_token.unsqueeze(1)], dim=1)
            
            generated_tokens = torch.stack(generated, dim=1)  # [B, gen_len]
            all_generated.append(generated_tokens.detach().cpu())  # Move to CPU to save VRAM
            all_logprobs_cur.append(torch.stack(logprobs_cur_batch, dim=1).detach().cpu())
            all_logprobs_ref.append(torch.stack(logprobs_ref_batch, dim=1).detach().cpu())
            
            # Clear cache after each candidate to free memory
            if hasattr(torch, 'mps') and torch.backends.mps.is_available():
                torch.mps.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # Stack all generations: [B, M, gen_len] - move back to device when needed
        all_generated = torch.stack(all_generated, dim=1).to(input_ids.device)
        all_logprobs_cur = torch.stack(all_logprobs_cur, dim=1).to(input_ids.device)  # [B, M, gen_len]
        all_logprobs_ref = torch.stack(all_logprobs_ref, dim=1).to(input_ids.device)  # [B, M, gen_len]
        
        # Compute rewards for each (input, generated) pair
        if B * M > 10:
            print(f"[GRPO] Computing rewards for {B} inputs x {M} candidates...", flush=True)
        rewards = []
        for b in range(B):
            input_b = input_ids[b:b+1]  # [1, T_in]
            rewards_b = []
            for m in range(M):
                gen_bm = all_generated[b, m]  # [gen_len]
                # Compute reward (can be async/parallel)
                try:
                    r = rewards_fn(input_b, gen_bm.unsqueeze(0))  # Should return tensor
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
                    # Fallback reward if computation fails
                    rewards_b.append(0.0)
            rewards.append(torch.tensor(rewards_b, device=input_ids.device, dtype=torch.float32))  # [M]

        rewards = torch.stack(rewards, dim=0)  # [B, M]
        
        # Group-normalized advantages (z-score per input)
        mu = rewards.mean(dim=1, keepdim=True)  # [B, 1]
        sd = rewards.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-8)  # [B, 1]
        A = (rewards - mu) / sd  # [B, M]
        A = A.detach()  # Advantage is a weight, no gradient
        
        # Sum logprobs over generation length: [B, M]
        total_logp_cur = all_logprobs_cur.sum(dim=-1)  # [B, M]
        total_logp_ref = all_logprobs_ref.sum(dim=-1)  # [B, M]
        
        # GRPO objective:
        #   L = -E[A * log π(a|s)] + beta * KL(π_θ || π_ref)
        kl_est = (total_logp_cur - total_logp_ref).mean()
        policy_term = -(A * total_logp_cur).mean()
        grpo_loss = policy_term + self.cfg.beta_kl * kl_est
        
        with torch.no_grad():
            # Compute entropy for monitoring
            logits_sample, _ = self.policy(input_ids, None)
            probs = F.softmax(logits_sample[:, -1, :], dim=-1)
            ent = -(probs * torch.log(probs + 1e-10)).sum(dim=-1).mean()
        
        loss_val = float(grpo_loss.detach().item())
        stats = {
            "loss": loss_val,
            "policy": float(policy_term.detach().item()),
            "kl": float(kl_est.detach().item()),
            "entropy": float(ent.item()),
            "reward_mean": float(rewards.mean().item()),
            "reward_std": float(rewards.std().item()),
            "reward_min": float(rewards.min().item()),
            "reward_max": float(rewards.max().item()),
        }
        
        return grpo_loss, stats
