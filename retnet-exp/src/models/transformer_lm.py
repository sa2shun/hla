"""
Transformer Language Model (1.3B baseline)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class TransformerBlock(nn.Module):
    """Transformer decoder block with pre-norm architecture."""
    
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        ffn_size: int,
        dropout: float = 0.1,
        layer_norm_eps: float = 1e-5,
        use_bias: bool = False,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        # Self-attention
        self.ln_1 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.attn = nn.MultiheadAttention(
            hidden_size,
            num_heads,
            dropout=dropout,
            bias=use_bias,
            batch_first=True,
        )
        
        # FFN
        self.ln_2 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, ffn_size, bias=use_bias),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_size, hidden_size, bias=use_bias),
            nn.Dropout(dropout),
        )
    
    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Pre-norm architecture
        residual = x
        x = self.ln_1(x)
        x_attn, _ = self.attn(x, x, x, attn_mask=attention_mask, need_weights=False)
        x = residual + x_attn
        
        residual = x
        x = self.ln_2(x)
        x = self.mlp(x)
        x = residual + x
        
        return x


class TransformerLM(nn.Module):
    """
    Transformer Language Model (Decoder-only)
    
    Args:
        vocab_size: Vocabulary size
        hidden_size: Hidden dimension
        num_layers: Number of transformer blocks
        num_heads: Number of attention heads
        ffn_size: Feed-forward network size
        max_seq_length: Maximum sequence length
        dropout: Dropout rate
        layer_norm_eps: LayerNorm epsilon
        use_bias: Whether to use bias in linear layers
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
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                hidden_size=hidden_size,
                num_heads=num_heads,
                ffn_size=ffn_size,
                dropout=dropout,
                layer_norm_eps=layer_norm_eps,
                use_bias=use_bias,
            )
            for _ in range(num_layers)
        ])
        
        # Output
        self.ln_f = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.head = nn.Linear(hidden_size, vocab_size, bias=False)
        
        # Tie weights (optional)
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
            attention_mask: [batch_size, seq_len] or [seq_len, seq_len] (causal mask)
        
        Returns:
            logits: [batch_size, seq_len, vocab_size]
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Create causal attention mask if not provided
        if attention_mask is None:
            # Generate causal mask: True for positions to mask
            causal_mask = self._generate_causal_mask(seq_len, device)
            attention_mask = causal_mask
        elif attention_mask.dim() == 2:
            # If 2D mask provided [batch_size, seq_len], convert to causal format
            # For now, use causal mask (can be extended to support padding masks)
            attention_mask = self._generate_causal_mask(seq_len, device)
        
        # Embeddings
        positions = torch.arange(0, seq_len, device=device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.embed_dropout(x)
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x, attention_mask=attention_mask)
        
        # Output
        x = self.ln_f(x)
        logits = self.head(x)
        
        return logits
    
    def _generate_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Generate causal attention mask."""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        return mask.bool()

