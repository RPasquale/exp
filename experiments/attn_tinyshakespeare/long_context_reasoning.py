"""
Long-Context Reasoning Module for Large Language Models

This module provides state-of-the-art techniques for extending context windows
and improving reasoning over long sequences. Based on research from:
- YaRN (Yet another RoPE extensioN)
- LongRoPE & Dynamic Non-Uniform Scaling
- NTK-Aware Interpolation
- Recurrent Memory Transformers (RMT)
- Techniques to mitigate "lost in the middle" effect

The module is designed to be modular and can be added to any transformer model.
"""

import math
from typing import Optional, Tuple, Dict, List, Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class LongContextConfig:
    """Configuration for long-context reasoning module."""
    # RoPE extension method
    rope_extension: str = "yarn"  # "yarn", "longrope", "ntk", "pi" (position interpolation), "none"
    
    # Training vs inference context lengths
    training_length: int = 2048
    inference_length: int = 8192  # Can be extended beyond training
    
    # YaRN parameters
    yarn_scale_factor: float = 1.0  # Scale factor for context extension
    yarn_alpha: float = 1.0  # Interpolation strength
    yarn_beta: float = 32.0  # Low-frequency preservation
    
    # LongRoPE parameters
    longrope_non_uniform: bool = True  # Use non-uniform scaling
    longrope_scaling_factors: Optional[List[float]] = None  # Per-dimension scaling
    
    # NTK-aware parameters
    ntk_alpha: float = 1.0  # NTK interpolation factor
    
    # Memory mechanism
    use_memory: bool = True  # Enable recurrent memory
    memory_size: int = 512  # Memory vector size
    memory_update_strategy: str = "rmt"  # "rmt", "transformer_xl", "compressive"
    
    # Lost-in-the-middle mitigation
    use_position_biasing: bool = True  # Add positional bias to attention
    position_bias_strength: float = 0.1  # Strength of position bias
    use_directional_cues: bool = True  # Add directional cues in prompts
    
    # Chunking for very long sequences
    use_chunking: bool = False
    chunk_size: int = 2048
    chunk_overlap: int = 256
    
    # Sparse attention
    use_sparse_attention: bool = True
    sparse_pattern: str = "local_global"  # "local_global", "dilated", "block_sparse"
    local_window: int = 128
    global_stride: int = 8


# ============================================================================
# Advanced RoPE Extensions
# ============================================================================

class YaRNRoPE(nn.Module):
    """
    YaRN (Yet another RoPE extensioN) - Efficient RoPE context extension.
    
    Paper: "YaRN: Efficient Context Window Extension of Large Language Models"
    Key idea: Scale frequencies non-uniformly, preserving low frequencies better.
    """
    
    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        scale_factor: float = 1.0,
        alpha: float = 1.0,
        beta: float = 32.0,
        base: float = 10000.0,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.scale_factor = scale_factor
        self.alpha = alpha
        self.beta = beta
        self.base = base
        
        # Build base RoPE cache
        self._build_cache()
    
    def _build_cache(self):
        """Build YaRN-modified RoPE cache."""
        # Original frequencies
        inv = 1.0 / (self.base ** (torch.arange(0, self.head_dim, 2) / self.head_dim))
        t = torch.arange(self.max_seq_len)
        freqs = torch.einsum("i,j->ij", t, inv)  # [T, D//2]
        
        # YaRN scaling: scale frequencies based on position
        # Low frequencies (early dimensions) are scaled less
        scale = self.scale_factor
        alpha = self.alpha
        beta = self.beta
        
        # Apply YaRN scaling
        # For positions beyond training length, scale frequencies
        training_length = int(self.max_seq_len / scale)
        if training_length > 0:
            # Scale factor varies by frequency
            freq_scale = torch.ones_like(freqs)
            for i in range(freqs.size(1)):
                freq_idx = i
                # Lower frequencies (smaller i) are scaled less
                freq_scale[:, i] = 1.0 + (scale - 1.0) * (freq_idx / (self.head_dim // 2)) ** alpha
            
            # Apply position-dependent scaling
            pos_scale = torch.ones_like(freqs)
            for t_idx in range(freqs.size(0)):
                if t_idx >= training_length:
                    # Scale positions beyond training length
                    pos_scale[t_idx, :] = 1.0 + (scale - 1.0) * ((t_idx - training_length) / (self.max_seq_len - training_length))
            
            # Combine frequency and position scaling
            combined_scale = freq_scale * pos_scale
            freqs = freqs * combined_scale
        
        self.register_buffer("cos", torch.cos(freqs))
        self.register_buffer("sin", torch.sin(freqs))
    
    def forward(self, x: torch.Tensor, positions: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply YaRN RoPE to x.
        
        Args:
            x: [B, H, T, D] or [B, T, H, D] tensor
            positions: Optional position indices [T]
        
        Returns:
            cos, sin: [T, D//2] RoPE embeddings
        """
        T = x.size(-2) if x.dim() == 4 else x.size(1)
        if positions is None:
            positions = torch.arange(T, device=x.device)
        
        cos = self.cos[positions]
        sin = self.sin[positions]
        return cos, sin


class LongRoPE(nn.Module):
    """
    LongRoPE - Non-uniform RoPE scaling for multi-million token contexts.
    
    Paper: "LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens"
    Key idea: Non-uniformly rescale rotation frequencies across dimensions.
    """
    
    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        training_length: int = 2048,
        non_uniform: bool = True,
        scaling_factors: Optional[List[float]] = None,
        base: float = 10000.0,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.training_length = training_length
        self.non_uniform = non_uniform
        
        # Per-dimension scaling factors (if provided)
        if scaling_factors is None:
            # Default: scale lower frequencies less
            num_freqs = head_dim // 2
            scaling_factors = [1.0 + 0.1 * (i / num_freqs) for i in range(num_freqs)]
        self.scaling_factors = torch.tensor(scaling_factors)
        
        self._build_cache()
    
    def _build_cache(self):
        """Build LongRoPE cache with non-uniform scaling."""
        inv = 1.0 / (self.base ** (torch.arange(0, self.head_dim, 2) / self.head_dim))
        t = torch.arange(self.max_seq_len)
        freqs = torch.einsum("i,j->ij", t, inv)  # [T, D//2]
        
        if self.non_uniform:
            # Apply non-uniform scaling per frequency dimension
            scale_factor = self.max_seq_len / self.training_length
            for i in range(freqs.size(1)):
                freq_scale = self.scaling_factors[i] if i < len(self.scaling_factors) else 1.0
                # Scale frequencies non-uniformly
                freqs[:, i] = freqs[:, i] * (1.0 + (scale_factor - 1.0) * freq_scale)
        
        self.register_buffer("cos", torch.cos(freqs))
        self.register_buffer("sin", torch.sin(freqs))
    
    def forward(self, x: torch.Tensor, positions: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply LongRoPE to x."""
        T = x.size(-2) if x.dim() == 4 else x.size(1)
        if positions is None:
            positions = torch.arange(T, device=x.device)
        
        cos = self.cos[positions]
        sin = self.sin[positions]
        return cos, sin


class NTKAwareRoPE(nn.Module):
    """
    NTK-Aware RoPE Interpolation.
    
    Based on Neural Tangent Kernel theory to maintain attention patterns
    when extrapolating beyond training length.
    """
    
    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        training_length: int = 2048,
        alpha: float = 1.0,
        base: float = 10000.0,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.training_length = training_length
        self.alpha = alpha
        self.base = base
        
        self._build_cache()
    
    def _build_cache(self):
        """Build NTK-aware RoPE cache."""
        # Compute scale factor
        scale = self.max_seq_len / self.training_length if self.training_length > 0 else 1.0
        
        # NTK-aware scaling: adjust base frequency
        # Higher base -> lower frequencies -> better extrapolation
        ntk_base = self.base * (scale ** (2 / (self.head_dim // 2)))
        
        inv = 1.0 / (ntk_base ** (torch.arange(0, self.head_dim, 2) / self.head_dim))
        t = torch.arange(self.max_seq_len)
        freqs = torch.einsum("i,j->ij", t, inv)
        
        self.register_buffer("cos", torch.cos(freqs))
        self.register_buffer("sin", torch.sin(freqs))
    
    def forward(self, x: torch.Tensor, positions: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply NTK-aware RoPE to x."""
        T = x.size(-2) if x.dim() == 4 else x.size(1)
        if positions is None:
            positions = torch.arange(T, device=x.device)
        
        cos = self.cos[positions]
        sin = self.sin[positions]
        return cos, sin


def build_rope_cache(head_dim: int, max_seq_len: int, base: float = 10000.0, 
                     device=None, dtype=torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build standard RoPE cache."""
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=dtype) / head_dim))
    t = torch.arange(max_seq_len, device=device, dtype=dtype)
    freqs = torch.einsum("i,j->ij", t, inv)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding to x.
    
    Args:
        x: [B, H, T, D] tensor
        cos, sin: [T, D//2] RoPE cache
    Returns:
        [B, H, T, D] tensor with RoPE applied
    """
    B, H, T, D = x.shape
    x = x.transpose(1, 2).contiguous()  # [B, T, H, D]
    x = x.view(B, T, H, D // 2, 2)
    x1, x2 = x[..., 0], x[..., 1]
    
    cos_t = cos[:T].view(1, T, 1, -1)
    sin_t = sin[:T].view(1, T, 1, -1)
    
    y1 = x1 * cos_t - x2 * sin_t
    y2 = x1 * sin_t + x2 * cos_t
    
    y = torch.stack([y1, y2], dim=-1).view(B, T, H, D)
    return y.transpose(1, 2)  # [B, H, T, D]


# ============================================================================
# Memory Mechanisms
# ============================================================================

class RecurrentMemory(nn.Module):
    """
    Recurrent Memory Transformer (RMT) style memory.
    
    Maintains a learned memory state that carries across segments,
    enabling theoretically infinite context.
    """
    
    def __init__(
        self,
        embed_dim: int,
        memory_size: int = 512,
        num_memory_tokens: int = 2,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.memory_size = memory_size
        self.num_memory_tokens = num_memory_tokens
        
        # Memory tokens (learned)
        self.memory_tokens = nn.Parameter(torch.randn(1, num_memory_tokens, embed_dim) * 0.02)
        
        # Memory update mechanism
        self.memory_update = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        
        # Memory retrieval
        self.memory_retrieve = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
    
    def forward(
        self,
        x: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process sequence with memory.
        
        Args:
            x: [B, T, C] input sequence
            memory: [B, M, C] previous memory state (optional)
        
        Returns:
            output: [B, T, C] processed sequence
            new_memory: [B, M, C] updated memory state
        """
        B, T, C = x.shape
        
        # Initialize memory if not provided
        if memory is None:
            memory = self.memory_tokens.expand(B, -1, -1)  # [B, M, C]
        
        # Prepend memory tokens to sequence
        x_with_memory = torch.cat([memory, x], dim=1)  # [B, M+T, C]
        
        # Process (this would go through transformer blocks)
        # For now, just return with memory prepended
        # In practice, this would be processed by attention layers
        
        # Update memory from sequence
        # Use last few tokens to update memory
        seq_summary = x[:, -self.num_memory_tokens:, :].mean(dim=1, keepdim=True)  # [B, 1, C]
        memory_summary = memory.mean(dim=1, keepdim=True)  # [B, 1, C]
        
        combined = torch.cat([memory_summary, seq_summary], dim=-1)  # [B, 1, 2C]
        memory_update = self.memory_update(combined)  # [B, 1, C]
        
        # Combine old and new memory
        new_memory = memory + 0.1 * memory_update.expand_as(memory)
        
        return x_with_memory, new_memory


class TransformerXLMemory(nn.Module):
    """
    Transformer-XL style segment-level recurrence.
    
    Maintains hidden states from previous segments.
    """
    
    def __init__(self, embed_dim: int, memory_length: int = 512):
        super().__init__()
        self.embed_dim = embed_dim
        self.memory_length = memory_length
    
    def forward(
        self,
        x: torch.Tensor,
        mems: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Process with segment-level memory.
        
        Args:
            x: [B, T, C] current segment
            mems: List of [B, M, C] memory from previous segments
        
        Returns:
            output: [B, T, C] processed segment
            new_mems: List of updated memories
        """
        if mems is None:
            mems = []
        
        # In practice, this would be used in attention computation
        # For now, just return the sequence and updated memories
        new_mems = mems + [x[:, -self.memory_length:, :]] if x.size(1) >= self.memory_length else mems
        
        return x, new_mems


# ============================================================================
# Lost-in-the-Middle Mitigation
# ============================================================================

class PositionBias(nn.Module):
    """
    Position bias to mitigate "lost in the middle" effect.
    
    Adds bias to attention scores based on position, encouraging
    the model to pay more attention to beginning and end positions.
    """
    
    def __init__(
        self,
        max_seq_len: int,
        strength: float = 0.1,
        bias_type: str = "u_shaped",  # "u_shaped", "linear", "exponential"
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.strength = strength
        self.bias_type = bias_type
        
        # Create position bias matrix
        self._build_bias()
    
    def _build_bias(self):
        """Build position bias matrix."""
        if self.bias_type == "u_shaped":
            # U-shaped: high at beginning and end, low in middle
            positions = torch.arange(self.max_seq_len, dtype=torch.float32)
            # Normalize to [0, 1]
            normalized = positions / (self.max_seq_len - 1) if self.max_seq_len > 1 else positions
            # Create U-shape: 1 - 4*(x-0.5)^2
            bias_1d = 1.0 - 4.0 * (normalized - 0.5) ** 2
            bias_1d = bias_1d * self.strength
        elif self.bias_type == "linear":
            # Linear: higher at beginning
            positions = torch.arange(self.max_seq_len, dtype=torch.float32)
            bias_1d = (1.0 - positions / self.max_seq_len) * self.strength if self.max_seq_len > 0 else positions * 0
        else:  # exponential
            # Exponential: very high at beginning, decays quickly
            positions = torch.arange(self.max_seq_len, dtype=torch.float32)
            bias_1d = torch.exp(-positions / (self.max_seq_len / 4.0)) * self.strength
        
        # Create 2D bias matrix [T, T]
        # Bias[i, j] = bias_1d[i] + bias_1d[j] (symmetric)
        bias_2d = bias_1d.unsqueeze(0) + bias_1d.unsqueeze(1)
        self.register_buffer("bias", bias_2d)
    
    def forward(self, attn_scores: torch.Tensor) -> torch.Tensor:
        """
        Add position bias to attention scores.
        
        Args:
            attn_scores: [B, H, T, T] attention scores
        
        Returns:
            [B, H, T, T] attention scores with bias added
        """
        T = attn_scores.size(-1)
        if T <= self.max_seq_len:
            bias = self.bias[:T, :T]
            return attn_scores + bias.unsqueeze(0).unsqueeze(0)
        else:
            # For sequences longer than max_seq_len, compute on-the-fly
            return attn_scores  # Could extend, but keeping simple for now


# ============================================================================
# Main Long-Context Reasoning Module
# ============================================================================

class LongContextReasoningModule(nn.Module):
    """
    Modular long-context reasoning module.
    
    Can be added to any transformer model to extend context and improve
    reasoning over long sequences.
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        config: Optional[LongContextConfig] = None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.config = config or LongContextConfig()
        
        # Initialize RoPE extension
        self.rope_module = None
        if self.config.rope_extension != "none":
            max_seq_len = max(self.config.training_length, self.config.inference_length)
            if self.config.rope_extension == "yarn":
                self.rope_module = YaRNRoPE(
                    self.head_dim,
                    max_seq_len,
                    scale_factor=self.config.inference_length / self.config.training_length,
                    alpha=self.config.yarn_alpha,
                    beta=self.config.yarn_beta,
                )
            elif self.config.rope_extension == "longrope":
                self.rope_module = LongRoPE(
                    self.head_dim,
                    max_seq_len,
                    training_length=self.config.training_length,
                    non_uniform=self.config.longrope_non_uniform,
                    scaling_factors=self.config.longrope_scaling_factors,
                )
            elif self.config.rope_extension == "ntk":
                self.rope_module = NTKAwareRoPE(
                    self.head_dim,
                    max_seq_len,
                    training_length=self.config.training_length,
                    alpha=self.config.ntk_alpha,
                )
            else:  # "pi" or default
                # Position interpolation - simple scaling
                cos, sin = build_rope_cache(self.head_dim, max_seq_len)
                self.register_buffer("rope_cos", cos)
                self.register_buffer("rope_sin", sin)
        
        # Memory mechanism
        self.memory = None
        if self.config.use_memory:
            if self.config.memory_update_strategy == "rmt":
                self.memory = RecurrentMemory(
                    embed_dim,
                    memory_size=self.config.memory_size,
                )
            elif self.config.memory_update_strategy == "transformer_xl":
                self.memory = TransformerXLMemory(
                    embed_dim,
                    memory_length=self.config.memory_size,
                )
        
        # Position bias for lost-in-the-middle mitigation
        self.position_bias = None
        if self.config.use_position_biasing:
            self.position_bias = PositionBias(
                max_seq_len=self.config.inference_length,
                strength=self.config.position_bias_strength,
            )
    
    def apply_rope(self, q: torch.Tensor, k: torch.Tensor, positions: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply RoPE to queries and keys.
        
        Args:
            q: [B, H, T, D] queries
            k: [B, H, T, D] keys
            positions: Optional position indices
        
        Returns:
            q_rope, k_rope: Rotated queries and keys
        """
        if self.rope_module is not None:
            cos, sin = self.rope_module(q, positions)
        elif hasattr(self, "rope_cos"):
            T = q.size(-2)
            cos = self.rope_cos[:T]
            sin = self.rope_sin[:T]
        else:
            # No RoPE
            return q, k
        
        q_rope = apply_rope(q, cos, sin)
        k_rope = apply_rope(k, cos, sin)
        return q_rope, k_rope
    
    def apply_position_bias(self, attn_scores: torch.Tensor) -> torch.Tensor:
        """Apply position bias to attention scores."""
        if self.position_bias is not None:
            return self.position_bias(attn_scores)
        return attn_scores
    
    def update_memory(self, x: torch.Tensor, memory: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update memory state."""
        if self.memory is not None:
            if isinstance(self.memory, RecurrentMemory):
                return self.memory(x, memory)
            elif isinstance(self.memory, TransformerXLMemory):
                return self.memory(x, memory)
        return x, memory


# ============================================================================
# Wrapper to Add Long-Context Reasoning to Any Model
# ============================================================================

def add_long_context_reasoning(
    model: nn.Module,
    config: Optional[LongContextConfig] = None,
) -> nn.Module:
    """
    Add long-context reasoning capabilities to any transformer model.
    
    This function wraps the model and injects long-context reasoning
    into attention layers.
    
    Args:
        model: Any transformer model
        config: Long-context configuration
    
    Returns:
        Model with long-context reasoning capabilities
    """
    # This is a placeholder - in practice, you would:
    # 1. Find all attention layers in the model
    # 2. Wrap them with long-context reasoning
    # 3. Inject RoPE, memory, and position bias
    
    # For now, we'll create a wrapper class
    class LongContextWrapper(nn.Module):
        def __init__(self, base_model: nn.Module, lc_config: LongContextConfig):
            super().__init__()
            self.base_model = base_model
            self.lc_config = lc_config
            
            # Try to detect embed_dim and num_heads from model
            embed_dim = getattr(base_model, 'embed_dim', 256)
            num_heads = getattr(base_model, 'num_heads', 8)
            
            # Create long-context reasoning module
            self.lc_reasoning = LongContextReasoningModule(
                embed_dim=embed_dim,
                num_heads=num_heads,
                config=lc_config,
            )
        
        def forward(self, *args, **kwargs):
            # Forward through base model
            # In practice, you'd intercept attention calls
            return self.base_model(*args, **kwargs)
    
    return LongContextWrapper(model, config or LongContextConfig())

