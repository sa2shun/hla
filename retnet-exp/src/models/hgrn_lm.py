"""
HGRN (Hungry Hungry RetNet) Language Model
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from .retnet_lm import RetNetBlock, Retention


class HGRNRetention(Retention):
    """HGRN variant of retention mechanism."""
    
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        gate_fn: str = "swish",
        chunk_size: int = 512,
    ):
        super().__init__(hidden_size, num_heads, gate_fn, chunk_size)
        # HGRN uses different decay mechanism
        # Simplified: use different gamma initialization
        self.gamma = 1.0 - (2.0 ** (-4.0 - torch.arange(num_heads, dtype=torch.float32)))
        self.register_buffer('gamma_buffer', self.gamma)


class HGRNBlock(RetNetBlock):
    """HGRN block (similar to RetNet but with different retention)."""
    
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
        super(RetNetBlock, self).__init__()
        self.ln_1 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.retention = HGRNRetention(hidden_size, num_heads, gate_fn, chunk_size)
        self.ln_2 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, ffn_size, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_size, hidden_size, bias=False),
            nn.Dropout(dropout),
        )


class HGRNLM(nn.Module):
    """
    HGRN (Hungry Hungry RetNet) Language Model
    
    Similar interface to RetNetLM but with HGRN-specific retention mechanism.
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
        
        # HGRN blocks
        self.blocks = nn.ModuleList([
            HGRNBlock(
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
            attention_mask: Not used in HGRN (kept for interface compatibility)
        
        Returns:
            logits: [batch_size, seq_len, vocab_size]
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Embeddings
        positions = torch.arange(0, seq_len, device=device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.embed_dropout(x)
        
        # HGRN blocks
        for block in self.blocks:
            x = block(x)
        
        # Output
        x = self.ln_f(x)
        logits = self.head(x)
        
        return logits

