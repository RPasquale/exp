"""
Kimi Linear Attention Implementation

Implements Kimi Delta Attention (KDA) as described in:
- Kimi Linear: An Expressive, Efficient Attention Architecture (MoonshotAI, 2025)

Core components:
- KimiDeltaAttention: Linear attention with fine-grained per-channel gating
- HybridKimiLinearBlock: Alternates KDA and full attention (MLA)
- KimiLinearTransformer: Full transformer with 3:1 KDA:MLA ratio
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class KimiDeltaAttention(nn.Module):
    """
    Kimi Delta Attention (KDA) - Linear attention with fine-grained gating.
    
    The core equation is:
        S_t = (I - β_t k_t k_t^T) Diag(α_t) S_{t-1} + β_t k_t v_t^T
        o_t = S_t^T q_t
    
    Where:
    - α_t ∈ [0,1]^{d_k} is per-channel decay (fine-grained forgetting)
    - β_t ∈ [0,1] is learning rate gate (delta rule update strength)
    - S_t is the associative memory state [D, D]
    """
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, chunk_size: Optional[int] = None):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.chunk_size = chunk_size  # For future chunked optimization
        
        # QKV projections
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        
        # Gates: α (decay) and β (learning rate)
        # α: per-channel decay gate [B, T, D] -> [B, T, num_heads, head_dim]
        # β: scalar learning rate gate [B, T] -> [B, T, 1]
        self.alpha_gate = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid()  # α ∈ [0, 1]
        )
        self.beta_gate = nn.Sequential(
            nn.Linear(embed_dim, num_heads),
            nn.Sigmoid()  # β ∈ [0, 1], per-head
        )
        
        # Output projection
        self.out = nn.Linear(embed_dim, embed_dim, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass of KDA.
        
        Args:
            x: [B, T, C] input sequence
            attn_mask: Optional attention mask (for causal masking)
        
        Returns:
            [B, T, C] output sequence
        """
        B, T, C = x.size()
        
        # Project to Q, K, V
        qkv = self.qkv(x)  # [B, T, 3C]
        q, k, v = qkv.chunk(3, dim=-1)
        
        # Reshape for multi-head: [B, T, C] -> [B, H, T, D]
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, T, D]
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute gates
        # α: per-channel decay [B, T, C] -> [B, T, C] -> [B, H, T, D]
        alpha = self.alpha_gate(x)  # [B, T, C]
        alpha = alpha.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, T, D]
        
        # β: per-head learning rate [B, T] -> [B, H, T, 1]
        beta = self.beta_gate(x)  # [B, T, H]
        beta = beta.transpose(1, 2).unsqueeze(-1)  # [B, H, T, 1]
        
        # Sequential KDA update (chunked version can be added later)
        # MEMORY OPTIMIZATION: Clear state periodically to reduce memory accumulation
        outputs = []
        for h in range(self.num_heads):
            # State matrix for this head: [B, D, D]
            S = torch.zeros(B, self.head_dim, self.head_dim, device=x.device, dtype=x.dtype)
            head_outputs = []
            
            for t in range(T):
                # Get current timestep values
                q_t = q[:, h, t, :]  # [B, D]
                k_t = k[:, h, t, :]  # [B, D]
                v_t = v[:, h, t, :]  # [B, D]
                alpha_t = alpha[:, h, t, :]  # [B, D]
                beta_t = beta[:, h, t, :]  # [B, 1]
                
                # Apply causal mask if needed
                if attn_mask is not None:
                    # For causal: only attend to current and previous tokens
                    # This is handled by the sequential nature, but we can skip if mask says so
                    if t > 0 and attn_mask is not None:
                        # Check if we should attend (simplified for causal)
                        pass
                
                # KDA update: S_t = (I - β_t k_t k_t^T) Diag(α_t) S_{t-1} + β_t k_t v_t^T
                # Step 1: Diag(α_t) S_{t-1}
                alpha_diag = torch.diag_embed(alpha_t)  # [B, D, D]
                S_decayed = torch.bmm(alpha_diag, S)  # [B, D, D]
                
                # Step 2: (I - β_t k_t k_t^T) applied to decayed state
                I = torch.eye(self.head_dim, device=x.device, dtype=x.dtype).unsqueeze(0)  # [1, D, D]
                k_outer = torch.bmm(k_t.unsqueeze(2), k_t.unsqueeze(1))  # [B, D, D]
                update_matrix = I - beta_t.unsqueeze(-1) * k_outer  # [B, D, D]
                S = torch.bmm(update_matrix, S_decayed)
                
                # Step 3: Add delta update: + β_t k_t v_t^T
                kv_update = beta_t.unsqueeze(-1) * torch.bmm(k_t.unsqueeze(2), v_t.unsqueeze(1))  # [B, D, D]
                S = S + kv_update
                
                # Step 4: Compute output: o_t = S_t^T q_t
                o_t = torch.bmm(q_t.unsqueeze(1), S.transpose(1, 2)).squeeze(1)  # [B, D]
                head_outputs.append(o_t)
                
                # MEMORY OPTIMIZATION: Periodically clear intermediate tensors for long sequences
                if t % 32 == 0 and t > 0:
                    if hasattr(torch, 'mps') and torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                    elif torch.cuda.is_available():
                        torch.cuda.empty_cache()
            
            # Stack outputs for this head: [B, T, D]
            head_output = torch.stack(head_outputs, dim=1)
            outputs.append(head_output)
            
            # Clear state after each head to free memory
            del S
            if hasattr(torch, 'mps') and torch.backends.mps.is_available():
                torch.mps.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # Concatenate heads: [B, T, H, D] -> [B, T, C]
        y = torch.cat(outputs, dim=-1)  # [B, T, C]
        
        # Apply output projection
        y = self.out(y)
        y = self.proj_drop(y)
        
        return y


class MultiHeadSelfAttention(nn.Module):
    """
    Standard full attention (MLA - Multi-head Linear Attention, but actually softmax attention).
    This is used in the hybrid 3:1 ratio.
    """
    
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


class HybridKimiLinearBlock(nn.Module):
    """
    Hybrid block that can be either KDA or full attention (MLA).
    Used to construct the 3:1 KDA:MLA ratio.
    """
    
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0, 
                 dropout: float = 0.0, use_kda: bool = True):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        if use_kda:
            self.attn = KimiDeltaAttention(embed_dim, num_heads, dropout)
        else:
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


class KimiLinearTransformer(nn.Module):
    """
    Full transformer with Kimi Linear architecture.
    Uses 3:1 ratio of KDA:MLA blocks (3 KDA layers, 1 full attention layer).
    
    This matches the hybrid architecture described in the paper.
    """
    
    def __init__(self, vocab_size: int, block_size: int, embed_dim: int = 256, depth: int = 6,
                 num_heads: int = 8, dropout: float = 0.1, kda_ratio: int = 3):
        """
        Args:
            vocab_size: Vocabulary size
            block_size: Maximum sequence length
            embed_dim: Embedding dimension
            depth: Total number of transformer blocks
            num_heads: Number of attention heads
            dropout: Dropout rate
            kda_ratio: Number of KDA blocks per MLA block (default 3 for 3:1 ratio)
        """
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, block_size, embed_dim))
        self.drop = nn.Dropout(dropout)
        
        # Build hybrid blocks: 3 KDA : 1 MLA pattern
        self.blocks = nn.ModuleList()
        for i in range(depth):
            # Every (kda_ratio + 1)th block is full attention, others are KDA
            use_kda = (i % (kda_ratio + 1)) != kda_ratio
            self.blocks.append(
                HybridKimiLinearBlock(embed_dim, num_heads, mlp_ratio=4.0, dropout=dropout, use_kda=use_kda)
            )
        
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
                multi_token: bool = True, prediction_steps: Optional[list] = None):
        """
        Args:
            idx: [B, T] input sequence
            targets: [B, T] target sequence (for next-token prediction, targets[i] = idx[i+1])
            multi_token: If True, compute loss at multiple future positions (default: True, always enabled)
            prediction_steps: List of offsets [1, 2, 4, 8, ...] for multi-token prediction (default: [1, 2, 4, 8])
        """
        # idx: [B, T]
        B, T = idx.size()
        assert T <= self.block_size
        pos = self.pos_emb[:, :T, :]
        x = self.tok_emb(idx) + pos
        x = self.drop(x)
        
        # Causal mask: allow attending to current and previous tokens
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
                losses = []
                for step in prediction_steps:
                    if step < T:
                        end_pos = T - step + 1
                        if end_pos > 0:
                            pred_logits = logits[:, :end_pos, :]  # [B, end_pos, V]
                            pred_targets = targets[:, step-1:step-1+end_pos]  # [B, end_pos]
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
                # Standard next-token prediction
                loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

