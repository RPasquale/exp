import math
from typing import Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.out = nn.Linear(embed_dim, embed_dim, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [B, T, C]
        B, T, C = x.size()
        qkv = self.qkv(x)  # [B, T, 3C]
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # [B,H,T,D]
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B,H,T,T]
        if attn_mask is not None:
            att = att.masked_fill(attn_mask == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v  # [B,H,T,D]
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.out(y)
        y = self.proj_drop(y)
        return y


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.ln2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(mlp_ratio * embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), attn_mask)
        x = x + self.mlp(self.ln2(x))
        return x


class TinyShakespeareTransformer(nn.Module):
    def __init__(self, vocab_size: int, block_size: int, embed_dim: int = 256, depth: int = 6,
                 num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, block_size, embed_dim))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio=4.0, dropout=dropout)
            for _ in range(depth)
        ])
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None, 
                multi_token: bool = True, prediction_steps: Optional[List[int]] = None):
        """
        Args:
            idx: [B, T] input sequence
            targets: [B, T] target sequence (for next-token prediction, targets[i] = idx[i+1])
            multi_token: If True, compute loss at multiple future positions (default: True, always enabled)
            prediction_steps: List of offsets [1, 2, 4, 8, ...] (default: [1, 2, 4, 8])
        """
        # idx: [B, T]
        B, T = idx.size()
        assert T <= self.block_size
        pos = self.pos_emb[:, :T, :]
        x = self.tok_emb(idx) + pos
        x = self.drop(x)
        # causal mask: allow attending to current and previous tokens
        causal_mask = torch.tril(torch.ones(T, T, device=idx.device, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)
        for block in self.blocks:
            x = block(x, causal_mask)
        x = self.ln_f(x)
        logits = self.head(x)  # [B, T, V]

        loss = None
        if targets is not None:
            # Multi-token prediction is always enabled (permanent feature)
            if prediction_steps is None:
                prediction_steps = [1, 2, 4, 8]  # Default steps
            
            if multi_token and prediction_steps:
                # Multi-token prediction: predict tokens at multiple future positions
                # For step=k: at position t, predict token at position t+k
                # Since targets[i] = idx[i+1], to predict token at t+k, we need targets[t+k-1]
                losses = []
                for step in prediction_steps:
                    if step < T:
                        # At position t in logits, predict token at position t+step in original sequence
                        # Since targets[t] = idx[t+1], we need targets[t+step-1] for token at idx[t+step]
                        end_pos = T - step + 1  # Last valid position to predict from
                        if end_pos > 0:
                            pred_logits = logits[:, :end_pos, :]  # [B, end_pos, V]
                            # For step=k, we want targets[t+k-1] where t is position in logits
                            # So targets[:, step-1:step-1+end_pos]
                            pred_targets = targets[:, step-1:step-1+end_pos]  # [B, end_pos]
                            if pred_logits.size(1) > 0 and pred_targets.size(1) == pred_logits.size(1):
                                step_loss = F.cross_entropy(
                                    pred_logits.reshape(-1, pred_logits.size(-1)),
                                    pred_targets.reshape(-1)
                                )
                                losses.append(step_loss)
                if losses:
                    # Weighted average: closer predictions weighted more (1/step gives higher weight to closer)
                    weights = [1.0 / step for step in prediction_steps if step < T and T - step + 1 > 0]
                    if len(weights) == len(losses) and len(weights) > 0:
                        weights = torch.tensor(weights, device=idx.device, dtype=torch.float32)
                        weights = weights / weights.sum()
                        loss = sum(w * l for w, l in zip(weights, losses))
                    else:
                        # Fallback if weights don't match
                        loss = sum(losses) / len(losses)
                else:
                    # Fallback to standard next-token
                    loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
            else:
                # Standard next-token prediction
                loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss


