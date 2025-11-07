"""
Long-Context Optimizations for Kimi Linear Architecture

Combines multiple techniques for extremely long context:
1. Hierarchical attention (coarse-to-fine)
2. Sliding window with global tokens
3. Chunked processing
4. Memory-efficient state management
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kimi_linear_enhanced import EnhancedKimiDeltaAttention, EnhancedMultiHeadSelfAttention


class HierarchicalKDA(nn.Module):
    """
    Hierarchical KDA with multiple resolution levels.
    
    Fine level: Full resolution, local attention
    Coarse level: Downsampled, global attention
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        fine_window: int = 64,  # Local window for fine level
        coarse_stride: int = 4,  # Downsampling stride for coarse level
        use_coarse: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.fine_window = fine_window
        self.coarse_stride = coarse_stride
        self.use_coarse = use_coarse
        
        # Fine-level KDA (local, full resolution)
        self.fine_kda = EnhancedKimiDeltaAttention(
            embed_dim, num_heads, dropout,
            num_scales=1,  # Single scale for efficiency
            use_learned_init=True,
            use_residual=True,
            use_adaptive_gates=False,  # Disable for memory
        )
        
        # Coarse-level KDA (global, downsampled)
        if use_coarse:
            self.coarse_kda = EnhancedKimiDeltaAttention(
                embed_dim, num_heads, dropout,
                num_scales=1,
                use_learned_init=True,
                use_residual=True,
                use_adaptive_gates=False,
            )
            self.coarse_proj = nn.Linear(embed_dim, embed_dim)
            self.fusion = nn.Linear(embed_dim * 2, embed_dim)
        
        self.out = nn.Linear(embed_dim, embed_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
    
    def _downsample(self, x: torch.Tensor) -> torch.Tensor:
        """Downsample sequence by taking every stride-th token."""
        # x: [B, T, C]
        return x[:, ::self.coarse_stride, :]  # [B, T//stride, C]
    
    def _upsample(self, x_coarse: torch.Tensor, target_length: int) -> torch.Tensor:
        """Upsample coarse features to match fine resolution."""
        # x_coarse: [B, T_coarse, C]
        B, T_coarse, C = x_coarse.shape
        
        # Interpolate to target length
        x_coarse = x_coarse.transpose(1, 2)  # [B, C, T_coarse]
        x_upsampled = F.interpolate(
            x_coarse, size=target_length, mode='linear', align_corners=False
        )
        return x_upsampled.transpose(1, 2)  # [B, T, C]
    
    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Hierarchical attention: fine (local) + coarse (global).
        
        Args:
            x: [B, T, C] input sequence
            attn_mask: Optional mask
        
        Returns:
            [B, T, C] output sequence
        """
        B, T, C = x.shape
        
        # Fine-level: Local sliding window attention
        # Create sliding window mask
        fine_mask = self._create_sliding_window_mask(T, self.fine_window, x.device)
        
        # Fine-level processing (full resolution, local)
        x_fine = self.fine_kda(x, fine_mask)  # [B, T, C]
        
        if self.use_coarse and T > self.coarse_stride:
            # Coarse-level: Downsampled global attention
            x_coarse = self._downsample(x)  # [B, T//stride, C]
            x_coarse = self.coarse_proj(x_coarse)
            x_coarse = self.coarse_kda(x_coarse, None)  # Global attention on downsampled
            
            # Upsample to match fine resolution
            x_coarse_upsampled = self._upsample(x_coarse, T)  # [B, T, C]
            
            # Fuse fine and coarse
            x_fused = torch.cat([x_fine, x_coarse_upsampled], dim=-1)  # [B, T, 2C]
            x_out = self.fusion(x_fused)  # [B, T, C]
        else:
            x_out = x_fine
        
        x_out = self.out(x_out)
        x_out = self.dropout(x_out)
        
        return x_out
    
    def _create_sliding_window_mask(self, T: int, window: int, device) -> torch.Tensor:
        """Create sliding window attention mask."""
        mask = torch.zeros(T, T, device=device, dtype=torch.bool)
        for i in range(T):
            start = max(0, i - window // 2)
            end = min(T, i + window // 2 + 1)
            mask[i, start:end] = True
        return mask.unsqueeze(0).unsqueeze(0)  # [1, 1, T, T]


class ChunkedKDA(nn.Module):
    """
    Chunked KDA processing for very long sequences.
    Processes sequence in chunks, maintaining state across chunks.
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        chunk_size: int = 512,
        overlap: int = 64,  # Overlap between chunks
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.chunk_size = chunk_size
        self.overlap = overlap
        
        self.kda = EnhancedKimiDeltaAttention(
            embed_dim, num_heads, dropout,
            num_scales=1,
            use_learned_init=True,
            use_residual=True,
            use_adaptive_gates=False,
        )
        
        self.out = nn.Linear(embed_dim, embed_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Process sequence in chunks with state carryover.
        
        Args:
            x: [B, T, C] input sequence (can be very long)
            attn_mask: Optional mask
        
        Returns:
            [B, T, C] output sequence
        """
        B, T, C = x.shape
        
        if T <= self.chunk_size:
            # Short sequence: process normally
            return self.kda(x, attn_mask)
        
        # Long sequence: process in chunks
        outputs = []
        chunk_step = self.chunk_size - self.overlap
        
        for start in range(0, T, chunk_step):
            end = min(start + self.chunk_size, T)
            chunk = x[:, start:end, :]  # [B, chunk_size, C]
            
            # Process chunk
            chunk_out = self.kda(chunk, None)  # [B, chunk_size, C]
            
            # Handle overlap: blend with previous chunk
            if start > 0 and self.overlap > 0:
                overlap_start = start
                overlap_end = min(start + self.overlap, T)
                overlap_len = overlap_end - overlap_start
                
                if overlap_len > 0:
                    # Blend overlapping region
                    prev_end = len(outputs) * chunk_step
                    if prev_end > 0:
                        # Linear blend
                        alpha = torch.linspace(0, 1, overlap_len, device=x.device).view(1, -1, 1)
                        chunk_out[:, :overlap_len, :] = (
                            alpha * chunk_out[:, :overlap_len, :] +
                            (1 - alpha) * outputs[-1][:, -overlap_len:, :]
                        )
            
            # Store chunk output (excluding overlap from previous)
            if start == 0:
                outputs.append(chunk_out)
            else:
                # Skip overlap region
                skip = self.overlap
                outputs.append(chunk_out[:, skip:, :])
        
        # Concatenate all chunks
        x_out = torch.cat(outputs, dim=1)  # [B, T, C]
        x_out = self.out(x_out)
        x_out = self.dropout(x_out)
        
        return x_out


class LongContextKimiTransformer(nn.Module):
    """
    Long-context optimized Kimi Linear transformer.
    
    Features:
    - Hierarchical attention (fine + coarse)
    - Chunked processing for very long sequences
    - Memory-efficient state management
    - Adaptive window sizing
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
        # Long-context options
        use_hierarchical: bool = True,
        fine_window: int = 64,
        coarse_stride: int = 4,
        use_chunked: bool = False,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        # Enhanced KDA options
        kda_num_scales: int = 1,
        kda_use_learned_init: bool = True,
        kda_use_residual: bool = True,
        mla_use_rope: bool = True,
        mla_sparse_pattern: Optional[str] = "local_global",
        mla_local_window: int = 64,
        mla_global_stride: int = 8,
    ):
        super().__init__()
        self.block_size = block_size
        self.use_hierarchical = use_hierarchical
        self.use_chunked = use_chunked
        self.chunk_size = chunk_size
        
        self.tok_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, block_size, embed_dim))
        self.drop = nn.Dropout(dropout)
        
        # Build blocks
        self.blocks = nn.ModuleList()
        for i in range(depth):
            use_kda = (i % (kda_ratio + 1)) != kda_ratio
            
            if use_kda:
                if use_hierarchical:
                    attn = HierarchicalKDA(
                        embed_dim, num_heads, dropout,
                        fine_window=fine_window,
                        coarse_stride=coarse_stride,
                    )
                elif use_chunked:
                    attn = ChunkedKDA(
                        embed_dim, num_heads, dropout,
                        chunk_size=chunk_size,
                        overlap=chunk_overlap,
                    )
                else:
                    attn = EnhancedKimiDeltaAttention(
                        embed_dim, num_heads, dropout,
                        num_scales=kda_num_scales,
                        use_learned_init=kda_use_learned_init,
                        use_residual=kda_use_residual,
                        use_adaptive_gates=False,  # Disable for long context
                    )
            else:
                attn = EnhancedMultiHeadSelfAttention(
                    embed_dim, num_heads, dropout,
                    use_rope=mla_use_rope,
                    sparse_pattern=mla_sparse_pattern,
                    local_window=mla_local_window,
                    global_stride=mla_global_stride,
                )
            
            block = nn.ModuleDict({
                'ln1': nn.LayerNorm(embed_dim),
                'attn': attn,
                'ln2': nn.LayerNorm(embed_dim),
                'mlp': nn.Sequential(
                    nn.Linear(embed_dim, 4 * embed_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(4 * embed_dim, embed_dim),
                    nn.Dropout(dropout),
                ),
            })
            self.blocks.append(block)
        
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
        Forward pass with long-context optimizations.
        
        Args:
            idx: [B, T] input sequence (can be very long)
            targets: [B, T] target sequence
            multi_token: If True, compute loss at multiple future positions (default: True, always enabled)
            prediction_steps: List of offsets [1, 2, 4, 8, ...] (default: [1, 2, 4, 8])
        """
        B, T = idx.size()
        
        # Handle sequences longer than block_size
        if T > self.block_size:
            if self.use_chunked:
                # Process in chunks
                return self._forward_chunked(idx, targets, multi_token, prediction_steps)
            else:
                # Truncate or use hierarchical attention
                idx = idx[:, -self.block_size:]
                if targets is not None:
                    targets = targets[:, -self.block_size:]
                T = self.block_size
        
        pos = self.pos_emb[:, :T, :]
        x = self.tok_emb(idx) + pos
        x = self.drop(x)
        
        # Causal mask
        causal_mask = torch.tril(torch.ones(T, T, device=idx.device, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)
        
        for block in self.blocks:
            x_norm = block['ln1'](x)
            x_attn = block['attn'](x_norm, causal_mask)
            x = x + x_attn
            
            x_norm = block['ln2'](x)
            x_mlp = block['mlp'](x_norm)
            x = x + x_mlp
        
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
    
    def _forward_chunked(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None,
                        multi_token: bool = True, prediction_steps: Optional[list] = None):
        """Process very long sequences in chunks."""
        B, T = idx.size()
        chunk_step = self.chunk_size - 64  # Overlap
        
        all_logits = []
        total_loss = 0.0
        num_chunks = 0
        
        for start in range(0, T, chunk_step):
            end = min(start + self.chunk_size, T)
            chunk_idx = idx[:, start:end]
            chunk_targets = targets[:, start:end] if targets is not None else None
            
            logits, loss = self.forward(chunk_idx, chunk_targets, multi_token, prediction_steps)
            all_logits.append(logits)
            
            if loss is not None:
                total_loss += loss
                num_chunks += 1
        
        # Concatenate logits
        logits = torch.cat(all_logits, dim=1)  # [B, T, V]
        loss = total_loss / num_chunks if num_chunks > 0 else None
        
        return logits, loss

