"""
RetNet Language Model
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


class Retention(nn.Module):
    """Retention mechanism for RetNet."""
    
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        gate_fn: str = "swish",
        chunk_size: int = 512,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.gate_fn = gate_fn
        self.chunk_size = chunk_size
        
        # Projections
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.g_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        
        # Retention parameters
        self.gamma = 1.0 - (2.0 ** (-5.0 - torch.arange(num_heads, dtype=torch.float32)))
        self.register_buffer('gamma_buffer', self.gamma)
    
    def forward(
        self,
        x: torch.Tensor,
        chunk_size: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Forward pass with parallel retention.
        
        Args:
            x: [batch_size, seq_len, hidden_size]
            chunk_size: Chunk size for parallel computation
        
        Returns:
            output: [batch_size, seq_len, hidden_size]
        """
        batch_size, seq_len, _ = x.shape
        chunk_size = chunk_size or self.chunk_size
        
        # Projections
        q = self.q_proj(x)  # [B, L, H]
        k = self.k_proj(x)  # [B, L, H]
        v = self.v_proj(x)  # [B, L, H]
        g = self.g_proj(x)  # [B, L, H]
        
        # Reshape for multi-head
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        g = g.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Apply gate
        if self.gate_fn == "swish":
            g = F.silu(g)
        elif self.gate_fn == "gelu":
            g = F.gelu(g)
        
        # Parallel retention computation
        # Simplified version: use chunked computation
        output = self._parallel_retention(q, k, v, g)
        
        # Output projection
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, seq_len, self.hidden_size)
        output = self.o_proj(output)
        
        return output
    
    def _parallel_retention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parallel retention computation.
        
        Args:
            q, k, v, g: [batch_size, num_heads, seq_len, head_dim]
        
        Returns:
            output: [batch_size, num_heads, seq_len, head_dim]
        """
        batch_size, num_heads, seq_len, head_dim = q.shape
        device = q.device
        
        # Get gamma values
        gamma = self.gamma_buffer.to(device).view(1, num_heads, 1, 1)
        
        # Compute retention scores
        # QK^T with decay
        scores = torch.einsum('bhid,bhjd->bhij', q, k)  # [B, H, L, L]
        
        # Apply decay mask
        decay_mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        for i in range(seq_len):
            for j in range(i + 1):
                decay_mask[i, j] = gamma[0, 0, 0, 0] ** (i - j)
        
        scores = scores * decay_mask.unsqueeze(0).unsqueeze(0)
        
        # Apply gate and compute output
        output = torch.einsum('bhij,bhjd->bhid', scores, v * g)
        
        return output


class RetNetBlock(nn.Module):
    """RetNet block."""
    
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        ffn_size: int,
        dropout: float = 0.1,
        layer_norm_eps: float = 1e-5,
        gate_fn: str = "swish",
        chunk_size: int = 512,
    ):
        super().__init__()
        self.ln_1 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.retention = Retention(hidden_size, num_heads, gate_fn, chunk_size)
        self.ln_2 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, ffn_size, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_size, hidden_size, bias=False),
            nn.Dropout(dropout),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.ln_1(x)
        x = self.retention(x)
        x = residual + x
        
        residual = x
        x = self.ln_2(x)
        x = self.mlp(x)
        x = residual + x
        
        return x


class RetNetLM(nn.Module):
    """
    RetNet Language Model
    
    Args:
        vocab_size: Vocabulary size
        hidden_size: Hidden dimension
        num_layers: Number of RetNet blocks
        num_heads: Number of attention heads
        ffn_size: Feed-forward network size
        max_seq_length: Maximum sequence length
        dropout: Dropout rate
        layer_norm_eps: LayerNorm epsilon
        use_bias: Whether to use bias in linear layers
        retention_heads: Number of retention heads
        chunk_size: Chunk size for parallel training
        use_gate: Whether to use gating
        gate_fn: Gate function (swish or gelu)
    """
    
    def __init__(
        self,
        vocab_size: int = 50257,
        hidden_size: int = 2048,
        num_layers: int = 24,
        num_heads: int = 16,
        ffn_size: int = 8192,
        max_seq_length: int = 2048,
        dropout: float = 0.1,
        layer_norm_eps: float = 1e-5,
        use_bias: bool = False,
        retention_heads: int = 16,
        chunk_size: int = 512,
        use_gate: bool = True,
        gate_fn: str = "swish",
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.max_seq_length = max_seq_length
        
        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.position_embedding = nn.Embedding(max_seq_length, hidden_size)
        self.embed_dropout = nn.Dropout(dropout)
        
        # RetNet blocks
        self.blocks = nn.ModuleList([
            RetNetBlock(
                hidden_size=hidden_size,
                num_heads=retention_heads,
                ffn_size=ffn_size,
                dropout=dropout,
                layer_norm_eps=layer_norm_eps,
                gate_fn=gate_fn,
                chunk_size=chunk_size,
            )
            for _ in range(num_layers)
        ])
        
        # Output
        self.ln_f = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.head = nn.Linear(hidden_size, vocab_size, bias=False)
        
        # Tie weights
        self.head.weight = self.token_embedding.weight
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: Not used in RetNet (kept for interface compatibility)
        
        Returns:
            logits: [batch_size, seq_len, vocab_size]
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Embeddings
        positions = torch.arange(0, seq_len, device=device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.embed_dropout(x)
        
        # RetNet blocks
        for block in self.blocks:
            x = block(x)
        
        # Output
        x = self.ln_f(x)
        logits = self.head(x)
        
        return logits

