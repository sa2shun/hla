"""
Tokenizer utilities
"""
import os
from typing import Optional, List, Union
import sentencepiece as spm


class Tokenizer:
    """Tokenizer wrapper for SentencePiece or HuggingFace tokenizers."""
    
    def __init__(
        self,
        tokenizer_path: str,
        tokenizer_type: str = "sentencepiece",
    ):
        self.tokenizer_path = tokenizer_path
        self.tokenizer_type = tokenizer_type
        
        if tokenizer_type == "sentencepiece":
            self.tokenizer = spm.SentencePieceProcessor()
            self.tokenizer.load(tokenizer_path)
        elif tokenizer_type == "huggingface":
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        else:
            raise ValueError(f"Unknown tokenizer type: {tokenizer_type}")
    
    def encode(
        self,
        text: Union[str, List[str]],
        add_special_tokens: bool = True,
    ) -> Union[List[int], List[List[int]]]:
        """Encode text to token IDs."""
        if self.tokenizer_type == "sentencepiece":
            if isinstance(text, str):
                return self.tokenizer.encode(text, out_type=int)
            else:
                return [self.tokenizer.encode(t, out_type=int) for t in text]
        else:
            return self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
    
    def decode(
        self,
        token_ids: Union[List[int], List[List[int]]],
        skip_special_tokens: bool = True,
    ) -> Union[str, List[str]]:
        """Decode token IDs to text."""
        if self.tokenizer_type == "sentencepiece":
            if isinstance(token_ids[0], list):
                return [self.tokenizer.decode(ids) for ids in token_ids]
            else:
                return self.tokenizer.decode(token_ids)
        else:
            return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)
    
    @property
    def vocab_size(self) -> int:
        """Get vocabulary size."""
        if self.tokenizer_type == "sentencepiece":
            return self.tokenizer.get_piece_size()
        else:
            return len(self.tokenizer)

