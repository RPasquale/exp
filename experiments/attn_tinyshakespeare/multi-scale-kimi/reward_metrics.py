"""
Task-specific reward metrics for GRPO training.
Each metric can be used as a reward function for specialized policy training.
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import math


def compute_bleu_score(reference: torch.Tensor, candidate: torch.Tensor, n_gram: int = 4, smoothing: bool = True) -> float:
    """
    Compute BLEU score between reference and candidate sequences.
    Simplified version focusing on precision of n-grams.
    
    Args:
        reference: [T_ref] reference sequence
        candidate: [T_cand] candidate sequence
        n_gram: maximum n-gram order (default 4)
    
    Returns:
        BLEU score in [0, 1]
    """
    def get_ngrams(seq: torch.Tensor, n: int) -> Dict[Tuple[int, ...], int]:
        """Extract n-grams from sequence with counts"""
        ngrams = {}
        for i in range(len(seq) - n + 1):
            ngram = tuple(seq[i:i+n].cpu().tolist())
            ngrams[ngram] = ngrams.get(ngram, 0) + 1
        return ngrams
    
    # Compute precision for each n-gram order
    precisions = []
    for n in range(1, n_gram + 1):
        ref_ngrams = get_ngrams(reference, n)
        cand_ngrams = get_ngrams(candidate, n)
        
        if len(cand_ngrams) == 0:
            precisions.append(0.0)
            continue
        
        # Count matches
        matches = sum(min(cand_ngrams.get(ng, 0), ref_ngrams.get(ng, 0)) for ng in cand_ngrams)
        total = sum(cand_ngrams.values())
        precisions.append(matches / total if total > 0 else 0.0)
    
    # Smoothing
    if smoothing:
        precisions = [max(p, 1e-9) for p in precisions]
    # Geometric mean of precisions
    bleu = math.exp(sum(math.log(p) for p in precisions) / len(precisions))
    
    # Brevity penalty
    ref_len = len(reference)
    cand_len = len(candidate)
    if cand_len < ref_len:
        bp = math.exp(1 - ref_len / cand_len) if cand_len > 0 else 0.0
    else:
        bp = 1.0
    
    return bleu * bp


def compute_rouge_l(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    """
    Compute ROUGE-L score (longest common subsequence based).
    
    Args:
        reference: [T_ref] reference sequence
        candidate: [T_cand] candidate sequence
    
    Returns:
        ROUGE-L F1 score in [0, 1]
    """
    ref_list = reference.cpu().tolist()
    cand_list = candidate.cpu().tolist()
    
    # Longest Common Subsequence
    def lcs(seq1: List[int], seq2: List[int]) -> int:
        m, n = len(seq1), len(seq2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i-1] == seq2[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        return dp[m][n]
    
    lcs_len = lcs(ref_list, cand_list)
    
    if lcs_len == 0:
        return 0.0
    
    precision = lcs_len / len(cand_list) if len(cand_list) > 0 else 0.0
    recall = lcs_len / len(ref_list) if len(ref_list) > 0 else 0.0
    
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def compute_perplexity_reward(model, input_ids: torch.Tensor, generated_ids: torch.Tensor) -> float:
    """
    Compute negative perplexity as reward (lower perplexity = higher reward).
    This rewards coherent, low-entropy generations.
    
    Args:
        model: Language model
        input_ids: [B, T_in] input context
        generated_ids: [B, T_gen] generated sequence
    
    Returns:
        Negative perplexity score (higher is better)
    """
    device = input_ids.device
    full_seq = torch.cat([input_ids, generated_ids], dim=1).to(device)
    gen_len = generated_ids.size(1)
    if gen_len == 0:
        return 0.0
    max_ctx = getattr(model, "block_size", full_seq.size(1))
    if full_seq.size(1) > max_ctx:
        full_seq = full_seq[:, -max_ctx:]
    
    # Handle multi-tokenization model
    if hasattr(model, 'use_char') and model.use_char:
        input_dict = {'char': full_seq}
        logits_dict, _ = model(input_dict, None)
        logits = logits_dict.get('char')
    else:
        logits, _ = model(full_seq, None)
    
    # Get logits for generated portion
    gen_logits = logits[:, -gen_len:, :]  # [B, T_gen, V]
    gen_log_probs = F.log_softmax(gen_logits, dim=-1)
    gen_tokens = generated_ids[:, -gen_len:].to(device).unsqueeze(-1)  # [B, T_gen, 1]
    
    # Negative log probability per token
    nll = -gen_log_probs.gather(2, gen_tokens).squeeze(-1)  # [B, T_gen]
    nll = nll.mean(dim=-1).mean().item()  # Average nll per token across batch
    
    # Return negative (so higher perplexity = lower reward)
    perplexity = math.exp(nll)
    return -perplexity / 100.0  # Normalize to reasonable range


def compute_length_reward(generated_ids: torch.Tensor, target_length: Optional[int] = None) -> float:
    """
    Reward based on generation length (encourages appropriate length).
    
    Args:
        generated_ids: [B, T] generated sequence
        target_length: Optional target length (if None, no penalty)
    
    Returns:
        Length-based reward
    """
    gen_len = generated_ids.size(-1)
    
    if target_length is None:
        # Reward longer generations (with diminishing returns)
        return math.log(1 + gen_len) / 10.0
    else:
        # Penalize deviation from target
        diff = abs(gen_len - target_length)
        return -diff / (target_length + 1)


def compute_diversity_reward(generated_ids: torch.Tensor) -> float:
    """
    Reward token diversity (encourages varied generations, not repetitive).
    
    Args:
        generated_ids: [B, T] generated sequence
    
    Returns:
        Diversity score (unique tokens / total tokens)
    """
    unique_tokens = len(torch.unique(generated_ids))
    total_tokens = generated_ids.numel()
    
    if total_tokens == 0:
        return 0.0
    
    diversity = unique_tokens / total_tokens
    return diversity


def compute_distinct_n(candidate: torch.Tensor, n: int = 2) -> float:
    """
    Distinct-n: number of unique n-grams divided by total n-grams.
    """
    length = len(candidate)
    if length < n:
        return 0.0
    ngrams = set()
    for i in range(length - n + 1):
        ngrams.add(tuple(candidate[i:i+n].cpu().tolist()))
    return len(ngrams) / (length - n + 1)


def compute_meteor_like(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    """
    Simplified METEOR-like score using unigram precision/recall with harmonic mean
    and slight penalty for fragmentation (not full METEOR).
    """
    ref_set = set(reference.cpu().tolist())
    cand_list = candidate.cpu().tolist()
    cand_set = set(cand_list)
    if len(cand_set) == 0 or len(ref_set) == 0:
        return 0.0
    matches = len(ref_set & cand_set)
    precision = matches / max(1, len(cand_set))
    recall = matches / max(1, len(ref_set))
    if precision + recall == 0:
        return 0.0
    fmean = (10 * precision * recall) / (recall + 9 * precision + 1e-9)
    # Fragmentation penalty (very rough): penalize many unique tokens vs matches
    penalty = 0.5 * (len(cand_set) - matches) / max(1, len(cand_set))
    return max(0.0, fmean * (1 - penalty))


def compute_cider_like(reference: torch.Tensor, candidate: torch.Tensor, n: int = 4) -> float:
    """
    Simplified CIDEr-like: TF-IDF n-gram cosine similarity (single reference)
    """
    def ngram_counts(seq: torch.Tensor, k: int) -> Dict[Tuple[int, ...], int]:
        counts = {}
        for i in range(max(0, len(seq) - k + 1)):
            ng = tuple(seq[i:i+k].cpu().tolist())
            counts[ng] = counts.get(ng, 0) + 1
        return counts
    
    scores = []
    for k in range(1, n+1):
        ref_counts = ngram_counts(reference, k)
        cand_counts = ngram_counts(candidate, k)
        if not cand_counts:
            scores.append(0.0)
            continue
        # IDF approx: use 1 for all (no corpus), keeps it a TF cosine
        ref_vec = ref_counts
        cand_vec = cand_counts
        # Cosine
        common = set(ref_vec.keys()) & set(cand_vec.keys())
        dot = sum(ref_vec[g] * cand_vec[g] for g in common)
        ref_norm = math.sqrt(sum(v*v for v in ref_vec.values()))
        cand_norm = math.sqrt(sum(v*v for v in cand_vec.values()))
        if ref_norm == 0 or cand_norm == 0:
            scores.append(0.0)
        else:
            scores.append(dot / (ref_norm * cand_norm))
    return sum(scores) / len(scores)


class RewardMetric:
    """Wrapper for a reward metric with optional parameters."""
    def __init__(self, name: str, metric_fn, weight: float = 1.0, **kwargs):
        self.name = name
        self.metric_fn = metric_fn
        self.weight = weight
        self.kwargs = kwargs
    
    def __call__(self, *args, **extra_kwargs):
        """Compute metric and scale by weight"""
        all_kwargs = {**self.kwargs, **extra_kwargs}
        score = self.metric_fn(*args, **all_kwargs)
        return self.weight * score


class MultiMetricReward:
    """
    Combines multiple metrics into a single reward function.
    Useful for multi-objective optimization.
    """
    def __init__(self, metrics: List[RewardMetric], normalize: bool = True):
        self.metrics = metrics
        self.normalize = normalize
    
    def __call__(self, *args, **kwargs) -> float:
        """Compute weighted sum of all metrics"""
        scores = []
        for metric in self.metrics:
            try:
                score = metric(*args, **kwargs)
                scores.append(score)
            except Exception as e:
                continue
        
        if len(scores) == 0:
            return 0.0
        
        total = sum(scores)
        
        if self.normalize:
            total = 1 / (1 + math.exp(-total))
        
        return total
    
    def get_metric_names(self) -> List[str]:
        return [m.name for m in self.metrics]


# Pre-configured reward functions for common tasks
def create_bleu_reward_fn(reference_fn=None, weight: float = 1.0):
    """Create BLEU-based reward function"""
    def reward_fn(input_ids: torch.Tensor, generated_ids: torch.Tensor) -> torch.Tensor:
        B = input_ids.size(0)
        rewards = []
        for b in range(B):
            if reference_fn is not None:
                ref = reference_fn(input_ids[b:b+1])
            else:
                ref = input_ids[b]
            bleu = compute_bleu_score(ref, generated_ids[b])
            rewards.append(bleu * weight)
        return torch.tensor(rewards, device=input_ids.device)
    return reward_fn


def create_rouge_reward_fn(reference_fn=None, weight: float = 1.0):
    """Create ROUGE-L based reward function"""
    def reward_fn(input_ids: torch.Tensor, generated_ids: torch.Tensor) -> torch.Tensor:
        B = input_ids.size(0)
        rewards = []
        for b in range(B):
            if reference_fn is not None:
                ref = reference_fn(input_ids[b:b+1])
            else:
                ref = input_ids[b]
            rouge = compute_rouge_l(ref, generated_ids[b])
            rewards.append(rouge * weight)
        return torch.tensor(rewards, device=input_ids.device)
    return reward_fn


def create_perplexity_reward_fn(model, weight: float = 1.0):
    """Create perplexity-based reward function"""
    def reward_fn(input_ids: torch.Tensor, generated_ids: torch.Tensor) -> torch.Tensor:
        B = input_ids.size(0)
        rewards = []
        for b in range(B):
            ppl_reward = compute_perplexity_reward(model, input_ids[b:b+1], generated_ids[b:b+1])
            rewards.append(ppl_reward * weight)
        return torch.tensor(rewards, device=input_ids.device)
    return reward_fn


def create_length_reward_fn(target_length: Optional[int] = None, weight: float = 1.0):
    """Create length-based reward function"""
    def reward_fn(input_ids: torch.Tensor, generated_ids: torch.Tensor) -> torch.Tensor:
        B = input_ids.size(0)
        rewards = []
        for b in range(B):
            len_reward = compute_length_reward(generated_ids[b], target_length)
            rewards.append(len_reward * weight)
        return torch.tensor(rewards, device=input_ids.device)
    return reward_fn


def create_diversity_reward_fn(weight: float = 1.0):
    """Create diversity-based reward function"""
    def reward_fn(input_ids: torch.Tensor, generated_ids: torch.Tensor) -> torch.Tensor:
        B = input_ids.size(0)
        rewards = []
        for b in range(B):
            div_reward = compute_diversity_reward(generated_ids[b])
            rewards.append(div_reward * weight)
        return torch.tensor(rewards, device=input_ids.device)
    return reward_fn


def create_distinct_n_reward_fn(n: int = 2, weight: float = 1.0):
    def reward_fn(input_ids: torch.Tensor, generated_ids: torch.Tensor) -> torch.Tensor:
        B = input_ids.size(0)
        rewards = []
        for b in range(B):
            rewards.append(compute_distinct_n(generated_ids[b], n=n) * weight)
        return torch.tensor(rewards, device=input_ids.device)
    return reward_fn


def create_meteor_reward_fn(reference_fn=None, weight: float = 1.0):
    def reward_fn(input_ids: torch.Tensor, generated_ids: torch.Tensor) -> torch.Tensor:
        B = input_ids.size(0)
        rewards = []
        for b in range(B):
            ref = reference_fn(input_ids[b:b+1]) if reference_fn is not None else input_ids[b]
            rewards.append(compute_meteor_like(ref, generated_ids[b]) * weight)
        return torch.tensor(rewards, device=input_ids.device)
    return reward_fn


def create_cider_reward_fn(reference_fn=None, weight: float = 1.0):
    def reward_fn(input_ids: torch.Tensor, generated_ids: torch.Tensor) -> torch.Tensor:
        B = input_ids.size(0)
        rewards = []
        for b in range(B):
            ref = reference_fn(input_ids[b:b+1]) if reference_fn is not None else input_ids[b]
            rewards.append(compute_cider_like(ref, generated_ids[b]) * weight)
        return torch.tensor(rewards, device=input_ids.device)
    return reward_fn

