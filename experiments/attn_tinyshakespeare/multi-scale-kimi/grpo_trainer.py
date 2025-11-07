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
            # For multi-tokenization, use character level for GRPO
            if hasattr(self.policy, 'use_char') and self.policy.use_char:
                # Multi-tokenization model - use char level
                input_dict = {'char': input_ids}
                logits_ref_dict, _ = self.reference(input_dict, None)
                logits_ref = logits_ref_dict.get('char')
            else:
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
            
            for t in range(gen_len):
                if current.size(1) >= max_total_len:
                    keep_len = max_total_len - 1
                    current = current[:, -keep_len:]
                
                with torch.no_grad():
                    if hasattr(self.reference, 'use_char') and self.reference.use_char:
                        ref_dict = {'char': current}
                        logits_ref_step_dict, _ = self.reference(ref_dict, None)
                        logits_ref_step = logits_ref_step_dict.get('char')
                    else:
                        logits_ref_step, _ = self.reference(current, None)
                
                # Policy forward - we need gradients for logprobs
                if hasattr(self.policy, 'use_char') and self.policy.use_char:
                    policy_dict = {'char': current}
                    logits_cur_dict, _ = self.policy(policy_dict, None)
                    logits_cur = logits_cur_dict.get('char')
                else:
                    logits_cur, _ = self.policy(current, None)
                
                next_logits_cur = logits_cur[:, -1, :]
                next_logits_ref = logits_ref_step[:, -1, :]
                
                next_token = self.sample_sequence(
                    next_logits_cur.unsqueeze(1),
                    self.cfg.temperature,
                    self.cfg.top_k,
                    self.cfg.top_p
                ).squeeze(1)
                
                logprobs_cur_step = F.log_softmax(next_logits_cur, dim=-1)
                logprobs_ref_step = F.log_softmax(next_logits_ref, dim=-1)
                logprob_cur = logprobs_cur_step.gather(1, next_token.unsqueeze(1)).squeeze(1)
                logprob_ref = logprobs_ref_step.gather(1, next_token.unsqueeze(1)).squeeze(1)
                
                generated.append(next_token)
                logprobs_cur_batch.append(logprob_cur)
                logprobs_ref_batch.append(logprob_ref)
                
                del logits_cur, logits_ref_step, logprobs_cur_step, logprobs_ref_step
                
                if current.size(1) < max_total_len:
                    current = torch.cat([current, next_token.unsqueeze(1)], dim=1)
                else:
                    current = torch.cat([current[:, 1:], next_token.unsqueeze(1)], dim=1)
                
                if t % 8 == 0:
                    if hasattr(torch, 'mps') and torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                    elif torch.cuda.is_available():
                        torch.cuda.empty_cache()
            
            generated_tokens = torch.stack(generated, dim=1)
            logprobs_cur_tokens = torch.stack(logprobs_cur_batch, dim=1)
            logprobs_ref_tokens = torch.stack(logprobs_ref_batch, dim=1)
            
            all_generated.append(generated_tokens.detach().cpu())
            all_logprobs_cur.append(logprobs_cur_tokens.detach().cpu())
            all_logprobs_ref.append(logprobs_ref_tokens.detach().cpu())
            
            del generated_tokens, logprobs_cur_tokens, logprobs_ref_tokens
            del current, generated, logprobs_cur_batch, logprobs_ref_batch
            
            if hasattr(torch, 'mps') and torch.backends.mps.is_available():
                torch.mps.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        all_generated = torch.stack(all_generated, dim=1)
        all_logprobs_cur = torch.stack(all_logprobs_cur, dim=1)
        all_logprobs_ref = torch.stack(all_logprobs_ref, dim=1)
        
        return all_generated, all_logprobs_cur, all_logprobs_ref

    def compute_loss_from_candidates(self, input_ids: torch.Tensor, all_generated: torch.Tensor,
                                     all_logprobs_cur: torch.Tensor, all_logprobs_ref: torch.Tensor,
                                     rewards: torch.Tensor):
        """
        Compute GRPO loss from pre-generated candidates and rewards.
        """
        device = input_ids.device
        all_generated = all_generated.to(device)
        all_logprobs_cur = all_logprobs_cur.to(device).requires_grad_(True)
        all_logprobs_ref = all_logprobs_ref.to(device)
        
        B, M, gen_len = all_generated.size()
        
        # Group-normalized advantages: normalize rewards within each input's group
        rewards = rewards.view(B, M)
        rewards_mean = rewards.mean(dim=1, keepdim=True)
        rewards_std = rewards.std(dim=1, keepdim=True).clamp_min(1e-6)
        advantages = (rewards - rewards_mean) / rewards_std
        
        # Policy gradient: -E[A * log π(a|s)]
        avg_logprobs_cur = all_logprobs_cur.mean(dim=2)
        policy_loss = -(advantages * avg_logprobs_cur).mean()
        
        # KL regularization: KL(π_θ || π_ref)
        avg_logprobs_ref = all_logprobs_ref.mean(dim=2)
        kl_div = (all_logprobs_cur - all_logprobs_ref).mean(dim=2).mean(dim=1).mean()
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
            generation_length: Length of continuation to generate (defaults to input length)
        
        Returns:
            Tuple[Tensor, Dict[str, float]]: (loss tensor, stats)
        """
        B, T_in = input_ids.size()
        M = self.cfg.group_M
        gen_len = int(generation_length) if generation_length is not None else int(T_in)
        gen_len = max(1, gen_len)
        max_total_len = self.policy.block_size if hasattr(self.policy, 'block_size') else 256
        
        # Generate candidates
        all_generated, all_logprobs_cur, all_logprobs_ref = self.generate_candidates(
            input_ids, generation_length
        )
        
        # Compute rewards for each (input, generated) pair
        if B * M > 10:
            print(f"[GRPO] Computing rewards for {B} inputs x {M} candidates...", flush=True)
        rewards = []
        for b in range(B):
            input_b = input_ids[b:b+1]
            rewards_b = []
            for m in range(M):
                gen_bm = all_generated[b, m].to(input_ids.device)
                try:
                    r = rewards_fn(input_b, gen_bm.unsqueeze(0))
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
            rewards.append(torch.tensor(rewards_b, device=input_ids.device, dtype=torch.float32))
        
        rewards = torch.stack(rewards, dim=0)
        
        # Compute loss
        loss, stats = self.compute_loss_from_candidates(
            input_ids, all_generated, all_logprobs_cur, all_logprobs_ref, rewards
        )
        
        return loss, stats

