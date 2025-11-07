"""
Multi-Tokenization Kimi Linear Transformer

Trains on multiple tokenization levels simultaneously:
- Character-level
- Subword-level (BPE)
- Word-level

Uses separate embedding layers for each level, with shared transformer blocks.
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kimi_linear_enhanced import (
    EnhancedKimiDeltaAttention,
    EnhancedMultiHeadSelfAttention,
    AdaptiveHybridKimiLinearBlock,
)


class MultiTokenizationKimiTransformer(nn.Module):
    """
    Kimi Linear transformer that processes multiple tokenization levels simultaneously.
    
    Architecture:
    - Separate embedding layers per tokenization level
    - Shared transformer blocks (process all levels)
    - Separate output heads per level
    - Combined loss from all levels
    """
    
    def __init__(
        self,
        char_vocab_size: int,
        subword_vocab_size: int,
        word_vocab_size: int,
        block_size: int,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        dropout: float = 0.1,
        kda_ratio: int = 3,
        use_char: bool = True,
        use_subword: bool = True,
        use_word: bool = True,
        # Enhanced options
        kda_num_scales: int = 1,
        kda_use_learned_init: bool = True,
        kda_use_residual: bool = True,
        kda_use_adaptive_gates: bool = False,  # Disable for memory
        mla_use_rope: bool = True,
        mla_sparse_pattern: Optional[str] = "local_global",
        mla_local_window: int = 64,
        mla_global_stride: int = 8,
        # Multi-tokenization options
        tokenization_weights: Optional[Dict[str, float]] = None,  # Weights for each level
    ):
        super().__init__()
        self.block_size = block_size
        self.use_char = use_char
        self.use_subword = use_subword
        self.use_word = use_word
        
        # Tokenization weights (for loss combination)
        if tokenization_weights is None:
            tokenization_weights = {
                'char': 0.4 if use_char else 0.0,
                'subword': 0.4 if use_subword else 0.0,
                'word': 0.2 if use_word else 0.0,
            }
            # Normalize
            total = sum(tokenization_weights.values())
            if total > 0:
                tokenization_weights = {k: v / total for k, v in tokenization_weights.items()}
        self.tokenization_weights = tokenization_weights
        
        # Separate embedding layers for each tokenization level
        if use_char:
            self.char_emb = nn.Embedding(char_vocab_size, embed_dim)
            self.char_pos_emb = nn.Parameter(torch.zeros(1, block_size, embed_dim))
        
        if use_subword:
            self.subword_emb = nn.Embedding(subword_vocab_size, embed_dim)
            self.subword_pos_emb = nn.Parameter(torch.zeros(1, block_size, embed_dim))
        
        if use_word:
            self.word_emb = nn.Embedding(word_vocab_size, embed_dim)
            self.word_pos_emb = nn.Parameter(torch.zeros(1, block_size, embed_dim))
        
        self.drop = nn.Dropout(dropout)
        
        # Shared transformer blocks (process all tokenization levels)
        self.blocks = nn.ModuleList()
        for i in range(depth):
            use_kda = (i % (kda_ratio + 1)) != kda_ratio
            self.blocks.append(
                AdaptiveHybridKimiLinearBlock(
                    embed_dim, num_heads, mlp_ratio=4.0, dropout=dropout,
                    use_kda=use_kda if not False else True,  # Fixed routing for now
                    learn_ratio=False,
                    kda_num_scales=kda_num_scales,
                    kda_use_learned_init=kda_use_learned_init,
                    kda_use_residual=kda_use_residual,
                    kda_use_adaptive_gates=kda_use_adaptive_gates,
                    mla_use_rope=mla_use_rope,
                    mla_sparse_pattern=mla_sparse_pattern,
                    mla_local_window=mla_local_window,
                    mla_global_stride=mla_global_stride,
                )
            )
        
        self.ln_f = nn.LayerNorm(embed_dim)
        
        # Separate output heads for each tokenization level
        if use_char:
            self.char_head = nn.Linear(embed_dim, char_vocab_size, bias=False)
        if use_subword:
            self.subword_head = nn.Linear(embed_dim, subword_vocab_size, bias=False)
        if use_word:
            self.word_head = nn.Linear(embed_dim, word_vocab_size, bias=False)
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(
        self,
        idx_dict: Dict[str, torch.Tensor],  # {'char': [B, T], 'subword': [B, T], 'word': [B, T]}
        targets_dict: Optional[Dict[str, torch.Tensor]] = None,
        multi_token: bool = True,
        prediction_steps: Optional[list] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Optional[torch.Tensor]]:
        """
        Forward pass on multiple tokenization levels.
        
        Args:
            idx_dict: Dict of input sequences per tokenization level
            targets_dict: Dict of target sequences per level
            multi_token: If True, compute loss at multiple future positions
            prediction_steps: List of offsets [1, 2, 4, 8, ...]
        
        Returns:
            (logits_dict, total_loss)
        """
        if prediction_steps is None:
            prediction_steps = [1, 2, 4, 8]
        
        # Process each tokenization level SEPARATELY
        # Each level trains on its own token distribution, learning that distribution's patterns
        # Multi-token prediction applies to each level, making each learn its distribution extra well
        logits_dict = {}
        losses_dict = {}
        
        for level in ['char', 'subword', 'word']:
            if level not in idx_dict:
                continue
            
            idx = idx_dict[level]  # [B, T] - tokens for THIS level's distribution
            targets = targets_dict.get(level) if targets_dict else None
            
            B, T = idx.size()
            assert T <= self.block_size
            
            # Get embeddings for this level (separate embedding per tokenization level)
            if level == 'char' and self.use_char:
                pos_emb = self.char_pos_emb[:, :T, :]
                x = self.char_emb(idx) + pos_emb
                head = self.char_head
            elif level == 'subword' and self.use_subword:
                pos_emb = self.subword_pos_emb[:, :T, :]
                x = self.subword_emb(idx) + pos_emb
                head = self.subword_head
            elif level == 'word' and self.use_word:
                pos_emb = self.word_pos_emb[:, :T, :]
                x = self.word_emb(idx) + pos_emb
                head = self.word_head
            else:
                continue
            
            x = self.drop(x)
            
            # Causal mask
            causal_mask = torch.tril(torch.ones(T, T, device=idx.device, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)
            
            # SHARED transformer blocks - all tokenization levels go through same weights
            # This allows the model to learn representations that work across all tokenization levels
            for block in self.blocks:
                x = block(x, causal_mask)
            
            x = self.ln_f(x)
            logits = head(x)  # [B, T, V_level] - separate head per level
            logits_dict[level] = logits
            
            # Compute loss for THIS level's distribution
            # Multi-token prediction makes the model learn THIS distribution extra well
            if targets is not None:
                if multi_token and prediction_steps:
                    losses = []
                    for step in prediction_steps:
                        if step < T:
                            end_pos = T - step + 1
                            if end_pos > 0:
                                pred_logits = logits[:, :end_pos, :]
                                pred_targets = targets[:, step-1:step-1+end_pos]
                                if pred_logits.size(1) > 0 and pred_targets.size(1) == pred_logits.size(1):
                                    step_loss = F.cross_entropy(
                                        pred_logits.reshape(-1, pred_logits.size(-1)),
                                        pred_targets.reshape(-1)
                                    )
                                    losses.append(step_loss)
                    if losses:
                        weights = [1.0 / step for step in prediction_steps if step < T and T - step + 1 > 0]
                        if len(weights) == len(losses) and len(weights) > 0:
                            weights = torch.tensor(weights, device=idx.device, dtype=torch.float32)
                            weights = weights / weights.sum()
                            loss = sum(w * l for w, l in zip(weights, losses))
                        else:
                            loss = sum(losses) / len(losses)
                    else:
                        loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
                else:
                    loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
                
                losses_dict[level] = loss
        
        # Combine losses from all tokenization levels
        # Each level contributes to the total loss, training the shared weights
        # on multiple distributions simultaneously
        total_loss = None
        if losses_dict:
            total_loss = sum(
                self.tokenization_weights.get(level, 0.0) * loss
                for level, loss in losses_dict.items()
            )
        
        return logits_dict, total_loss

