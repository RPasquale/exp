"""
Enhanced Kimi Linear Attention Implementation

Implements all architectural improvements:
- Multi-scale state matrices
- Learned state initialization
- Residual state updates
- Adaptive gate mechanisms
- RoPE in MLA
- Sparse attention patterns
- Adaptive KDA:MLA routing
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Helper Functions
# ============================================================================

def build_rope_cache(head_dim: int, max_seq_len: int, base: float = 10000.0, 
                     device=None, dtype=torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build RoPE cache for rotary position embeddings."""
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=dtype) / head_dim))
    t = torch.arange(max_seq_len, device=device, dtype=dtype)
    freqs = torch.einsum("i,j->ij", t, inv)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding to x.
    
    Args:
        x: [B, H, T, D] tensor (expected format)
        cos, sin: [T, D//2] RoPE cache
    Returns:
        [B, H, T, D] tensor with RoPE applied
    """
    B, H, T, D = x.shape
    # Reshape to [B, T, H, D] for easier processing
    x = x.transpose(1, 2).contiguous()  # [B, T, H, D]
    
    # Split into pairs
    x = x.view(B, T, H, D // 2, 2)
    x1, x2 = x[..., 0], x[..., 1]
    
    # Get cos/sin for this sequence length
    cos_t = cos[:T].view(1, T, 1, -1)  # [1, T, 1, D//2]
    sin_t = sin[:T].view(1, T, 1, -1)  # [1, T, 1, D//2]
    
    # Apply rotation
    y1 = x1 * cos_t - x2 * sin_t
    y2 = x1 * sin_t + x2 * cos_t
    
    # Reshape back
    y = torch.stack([y1, y2], dim=-1).view(B, T, H, D)
    return y.transpose(1, 2)  # Back to [B, H, T, D]


# ============================================================================
# Enhanced KDA with All Improvements
# ============================================================================

class EnhancedKimiDeltaAttention(nn.Module):
    """
    Enhanced KDA with:
    - Multi-scale state matrices
    - Learned state initialization
    - Residual state updates
    - Adaptive gate mechanisms
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        num_scales: int = 2,
        use_learned_init: bool = True,
        use_residual: bool = True,
        use_adaptive_gates: bool = True,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.num_scales = num_scales
        self.use_learned_init = use_learned_init
        self.use_residual = use_residual
        self.use_adaptive_gates = use_adaptive_gates
        
        # QKV projections
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        
        # Gates: α (decay) and β (learning rate)
        self.alpha_gate = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid()
        )
        self.beta_gate = nn.Sequential(
            nn.Linear(embed_dim, num_heads),
            nn.Sigmoid()
        )
        
        # Multi-scale: separate gates per scale
        if num_scales > 1:
            self.scale_weights = nn.Parameter(torch.ones(num_scales) / num_scales)
            self.alpha_gates_scale = nn.ModuleList([
                nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.Sigmoid())
                for _ in range(num_scales)
            ])
            self.beta_gates_scale = nn.ModuleList([
                nn.Sequential(nn.Linear(embed_dim, num_heads), nn.Sigmoid())
                for _ in range(num_scales)
            ])
        
        # Learned state initialization (per head, per scale)
        if use_learned_init:
            self.S_init = nn.ParameterList([
                nn.Parameter(torch.randn(num_heads, self.head_dim, self.head_dim) * 0.02)
                for _ in range(num_scales)
            ])
        
        # Residual mixing coefficient
        if use_residual:
            self.lambda_param = nn.Parameter(torch.tensor(0.5))
        
        # Adaptive gates: context-aware from previous state
        if use_adaptive_gates:
            self.alpha_context = nn.Sequential(
                nn.Linear(embed_dim + self.head_dim, embed_dim),  # + head_dim for pooled state
                nn.Sigmoid()
            )
            self.beta_context = nn.Sequential(
                nn.Linear(embed_dim + self.head_dim, num_heads),
                nn.Sigmoid()
            )
        
        # Output projection
        self.out = nn.Linear(embed_dim, embed_dim, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
    
    def _pool_state(self, S: torch.Tensor) -> torch.Tensor:
        """Pool state matrix to feature vector: [B, D, D] -> [B, D]"""
        # Use mean pooling over columns
        return S.mean(dim=1)  # [B, D]
    
    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Enhanced KDA forward pass with all improvements.
        
        Args:
            x: [B, T, C] input sequence
            attn_mask: Optional attention mask
        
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
        
        # Compute base gates
        alpha_base = self.alpha_gate(x)  # [B, T, C]
        alpha_base = alpha_base.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, T, D]
        beta_base = self.beta_gate(x)  # [B, T, H]
        beta_base = beta_base.transpose(1, 2).unsqueeze(-1)  # [B, H, T, 1]
        
        # Create identity matrix once (reused for all timesteps and heads)
        I = torch.eye(self.head_dim, device=x.device, dtype=x.dtype).unsqueeze(0)  # [1, D, D]
        
        # Multi-scale processing
        outputs = []
        for h in range(self.num_heads):
            # Initialize state matrices for all scales
            states = []
            for scale_idx in range(self.num_scales):
                if self.use_learned_init:
                    # Learned initialization: [head_dim, head_dim] -> [B, head_dim, head_dim]
                    S_init = self.S_init[scale_idx][h].unsqueeze(0).expand(B, -1, -1)
                else:
                    S_init = torch.zeros(B, self.head_dim, self.head_dim, device=x.device, dtype=x.dtype)
                states.append(S_init)
            
            head_outputs = []
            
            for t in range(T):
                q_t = q[:, h, t, :]  # [B, D]
                k_t = k[:, h, t, :]  # [B, D]
                v_t = v[:, h, t, :]  # [B, D]
                
                # Multi-scale outputs
                scale_outputs = []
                
                for scale_idx in range(self.num_scales):
                    S = states[scale_idx]
                    
                    # Get gates for this scale
                    if self.num_scales > 1:
                        alpha_t = self.alpha_gates_scale[scale_idx](x[:, t, :])  # [B, C]
                        alpha_t = alpha_t.view(B, self.num_heads, self.head_dim)[:, h, :]  # [B, D]
                        beta_t = self.beta_gates_scale[scale_idx](x[:, t, :])  # [B, H]
                        beta_t = beta_t[:, h].unsqueeze(-1)  # [B, 1]
                    else:
                        alpha_t = alpha_base[:, h, t, :]  # [B, D]
                        beta_t = beta_base[:, h, t, :]  # [B, 1]
                    
                    # Adaptive gates: context-aware from previous state
                    if self.use_adaptive_gates and t > 0:
                        S_pooled = self._pool_state(S)  # [B, D]
                        x_t = x[:, t, :]  # [B, C]
                        context = torch.cat([x_t, S_pooled], dim=-1)  # [B, C+D]
                        alpha_adapt_full = self.alpha_context(context)  # [B, C]
                        alpha_adapt = alpha_adapt_full.view(B, self.num_heads, self.head_dim)[:, h, :]  # [B, D]
                        beta_adapt_full = self.beta_context(context)  # [B, H]
                        beta_adapt = beta_adapt_full[:, h].unsqueeze(-1)  # [B, 1]
                        # Mix base and adaptive
                        alpha_t = 0.7 * alpha_t + 0.3 * alpha_adapt
                        beta_t = 0.7 * beta_t + 0.3 * beta_adapt
                    
                    # KDA update: S_t = (I - β_t k_t k_t^T) Diag(α_t) S_{t-1} + β_t k_t v_t^T
                    # MEMORY OPTIMIZATION: Reuse identity matrix (created once above)
                    alpha_diag = torch.diag_embed(alpha_t)  # [B, D, D]
                    S_decayed = torch.bmm(alpha_diag, S)  # [B, D, D]
                    
                    k_outer = torch.bmm(k_t.unsqueeze(2), k_t.unsqueeze(1))  # [B, D, D]
                    update_matrix = I - beta_t.unsqueeze(-1) * k_outer  # [B, D, D]
                    S_updated = torch.bmm(update_matrix, S_decayed)
                    
                    kv_update = beta_t.unsqueeze(-1) * torch.bmm(k_t.unsqueeze(2), v_t.unsqueeze(1))  # [B, D, D]
                    S_updated = S_updated + kv_update
                    
                    # Clear intermediate tensors immediately to save memory
                    del alpha_diag, S_decayed, k_outer, update_matrix, kv_update
                    
                    # Residual connection
                    if self.use_residual:
                        lambda_val = torch.sigmoid(self.lambda_param)
                        S_updated = lambda_val * S + (1 - lambda_val) * S_updated
                    
                    states[scale_idx] = S_updated
                    
                    # Compute output for this scale
                    o_t_scale = torch.bmm(q_t.unsqueeze(1), S_updated.transpose(1, 2)).squeeze(1)  # [B, D]
                    scale_outputs.append(o_t_scale)
                
                # Combine multi-scale outputs
                if self.num_scales > 1:
                    scale_weights = F.softmax(self.scale_weights, dim=0)  # [num_scales]
                    o_t = sum(w * out for w, out in zip(scale_weights, scale_outputs))
                else:
                    o_t = scale_outputs[0]
                
                head_outputs.append(o_t)
                
                # Aggressive memory optimization for multi-scale
                if t % 16 == 0 and t > 0:
                    if hasattr(torch, 'mps') and torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                    elif torch.cuda.is_available():
                        torch.cuda.empty_cache()
            
            head_output = torch.stack(head_outputs, dim=1)  # [B, T, D]
            outputs.append(head_output)
            
            # Clear states and intermediate tensors aggressively
            del states, head_outputs
            if hasattr(torch, 'mps') and torch.backends.mps.is_available():
                torch.mps.empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # Concatenate heads: [B, T, H, D] -> [B, T, C]
        y = torch.cat(outputs, dim=-1)  # [B, T, C]
        
        # Output projection
        y = self.out(y)
        y = self.proj_drop(y)
        
        return y


# ============================================================================
# Enhanced MLA with RoPE and Sparse Attention
# ============================================================================

class EnhancedMultiHeadSelfAttention(nn.Module):
    """
    Enhanced MLA with:
    - RoPE (Rotary Position Embeddings)
    - Sparse attention patterns (local + global)
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        use_rope: bool = True,
        sparse_pattern: Optional[str] = "local_global",
        local_window: int = 64,
        global_stride: int = 4,
        max_seq_len: int = 2048,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.use_rope = use_rope
        self.sparse_pattern = sparse_pattern
        self.local_window = local_window
        self.global_stride = global_stride
        
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.out = nn.Linear(embed_dim, embed_dim, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
        
        # RoPE cache
        if use_rope:
            self.register_buffer("rope_cos", None)
            self.register_buffer("rope_sin", None)
            self._build_rope_cache(max_seq_len)
    
    def _build_rope_cache(self, max_seq_len: int):
        """Build and cache RoPE embeddings."""
        cos, sin = build_rope_cache(self.head_dim, max_seq_len, device=None)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)
    
    def _sparse_attention_mask(self, T: int, device) -> torch.Tensor:
        """Create sparse attention mask."""
        if self.sparse_pattern is None:
            return None
        
        mask = torch.zeros(T, T, device=device, dtype=torch.bool)
        
        if self.sparse_pattern == "local_global":
            # Local: attend to tokens within window
            for i in range(T):
                start = max(0, i - self.local_window // 2)
                end = min(T, i + self.local_window // 2 + 1)
                mask[i, start:end] = True
                # Global: attend to every stride-th token
                mask[i, ::self.global_stride] = True
        
        elif self.sparse_pattern == "dilated":
            # Dilated attention
            for i in range(T):
                dilation = 2 ** (i % 3)  # Cycle through dilations
                mask[i, ::dilation] = True
        
        elif self.sparse_pattern == "block_sparse":
            # Block sparse: attend within blocks
            block_size = self.local_window
            for i in range(T):
                block_idx = i // block_size
                block_start = block_idx * block_size
                block_end = min((block_idx + 1) * block_size, T)
                mask[i, block_start:block_end] = True
        
        return mask.unsqueeze(0).unsqueeze(0)  # [1, 1, T, T]
    
    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Enhanced MLA forward pass.
        
        Args:
            x: [B, T, C] input sequence
            attn_mask: Optional attention mask
        
        Returns:
            [B, T, C] output sequence
        """
        B, T, C = x.size()
        
        qkv = self.qkv(x)  # [B, T, 3C]
        q, k, v = qkv.chunk(3, dim=-1)
        
        # Reshape: [B, T, C] -> [B, H, T, D]
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, T, D]
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Apply RoPE
        if self.use_rope and self.rope_cos is not None:
            q = apply_rope(q, self.rope_cos, self.rope_sin)
            k = apply_rope(k, self.rope_cos, self.rope_sin)
        
        # Compute attention
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, H, T, T]
        
        # Apply sparse mask if enabled
        if self.sparse_pattern is not None:
            sparse_mask = self._sparse_attention_mask(T, x.device)
            if sparse_mask is not None:
                att = att.masked_fill(~sparse_mask, float('-inf'))
        
        # Apply provided attention mask
        if attn_mask is not None:
            att = att.masked_fill(attn_mask == 0, float('-inf'))
        
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        
        y = att @ v  # [B, H, T, D]
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.out(y)
        y = self.proj_drop(y)
        
        return y


# ============================================================================
# Adaptive Hybrid Block with Learned Routing
# ============================================================================

class AdaptiveHybridKimiLinearBlock(nn.Module):
    """
    Hybrid block with adaptive KDA:MLA routing.
    Can learn which attention type to use per layer.
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        use_kda: bool = True,
        learn_ratio: bool = False,
        # Enhanced KDA options
        kda_num_scales: int = 2,
        kda_use_learned_init: bool = True,
        kda_use_residual: bool = True,
        kda_use_adaptive_gates: bool = True,
        # Enhanced MLA options
        mla_use_rope: bool = True,
        mla_sparse_pattern: Optional[str] = "local_global",
        mla_local_window: int = 64,
        mla_global_stride: int = 4,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.learn_ratio = learn_ratio
        
        self.ln1 = nn.LayerNorm(embed_dim)
        
        # Both attention types
        self.kda = EnhancedKimiDeltaAttention(
            embed_dim, num_heads, dropout,
            num_scales=kda_num_scales,
            use_learned_init=kda_use_learned_init,
            use_residual=kda_use_residual,
            use_adaptive_gates=kda_use_adaptive_gates,
        )
        
        self.mla = EnhancedMultiHeadSelfAttention(
            embed_dim, num_heads, dropout,
            use_rope=mla_use_rope,
            sparse_pattern=mla_sparse_pattern,
            local_window=mla_local_window,
            global_stride=mla_global_stride,
        )
        
        # Learned routing gate
        if learn_ratio:
            self.route_gate = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 4),
                nn.ReLU(),
                nn.Linear(embed_dim // 4, 1),
                nn.Sigmoid()
            )
        else:
            self.route_gate = None
            self.use_kda = use_kda
        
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
        """
        Forward with adaptive routing.
        
        Args:
            x: [B, T, C] input
            attn_mask: Optional mask
        
        Returns:
            [B, T, C] output
        """
        x_norm = self.ln1(x)
        
        if self.learn_ratio and self.route_gate is not None:
            # Learned routing: compute gate from input
            gate = self.route_gate(x_norm.mean(dim=1))  # [B, 1]
            gate = gate.unsqueeze(1).unsqueeze(1)  # [B, 1, 1] for broadcasting
            
            # Compute both attentions
            kda_out = self.kda(x_norm, attn_mask)
            mla_out = self.mla(x_norm, attn_mask)
            
            # Mix based on learned gate
            attn_out = gate * kda_out + (1 - gate) * mla_out
        else:
            # Fixed routing
            if self.use_kda:
                attn_out = self.kda(x_norm, attn_mask)
            else:
                attn_out = self.mla(x_norm, attn_mask)
        
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        
        return x


# ============================================================================
# Enhanced Transformer
# ============================================================================

class EnhancedKimiLinearTransformer(nn.Module):
    """
    Enhanced transformer with all improvements.
    """
    
    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        dropout: float = 0.1,
        kda_ratio: int = 3,
        # Enhanced options
        learn_ratio: bool = False,
        kda_num_scales: int = 1,  # Default to 1 for memory efficiency
        kda_use_learned_init: bool = True,
        kda_use_residual: bool = True,
        kda_use_adaptive_gates: bool = True,
        mla_use_rope: bool = True,
        mla_sparse_pattern: Optional[str] = "local_global",
        mla_local_window: int = 32,  # Smaller default for memory
        mla_global_stride: int = 8,  # Larger stride for memory
    ):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, block_size, embed_dim))
        self.drop = nn.Dropout(dropout)
        
        # Build enhanced hybrid blocks
        self.blocks = nn.ModuleList()
        for i in range(depth):
            use_kda = (i % (kda_ratio + 1)) != kda_ratio if not learn_ratio else None
            self.blocks.append(
                AdaptiveHybridKimiLinearBlock(
                    embed_dim, num_heads, mlp_ratio=4.0, dropout=dropout,
                    use_kda=use_kda if not learn_ratio else True,
                    learn_ratio=learn_ratio,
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
        Forward pass.
        
        Args:
            idx: [B, T] input sequence
            targets: [B, T] target sequence
            multi_token: If True, compute loss at multiple future positions (default: True, always enabled)
            prediction_steps: List of offsets [1, 2, 4, 8, ...] (default: [1, 2, 4, 8])
        """
        B, T = idx.size()
        assert T <= self.block_size
        
        pos = self.pos_emb[:, :T, :]
        x = self.tok_emb(idx) + pos
        x = self.drop(x)
        
        # Causal mask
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
        
        return logits, loss

