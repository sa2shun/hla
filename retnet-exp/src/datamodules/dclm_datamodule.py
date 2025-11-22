"""
DCLM DataModule for PyTorch Lightning
"""
import os
from typing import Optional
import torch
from torch.utils.data import Dataset, DataLoader
from lightning.pytorch import LightningDataModule
import numpy as np

from src.utils.tokenizer import Tokenizer


class LanguageModelDataset(Dataset):
    """Dataset for language modeling."""
    
    def __init__(
        self,
        data: np.ndarray,
        tokenizer: Tokenizer,
        sequence_length: int = 2048,
        overlap: int = 0,
    ):
        self.tokenizer = tokenizer
        self.sequence_length = sequence_length
        self.overlap = overlap
        
        # Store data (can be numpy array or list)
        if isinstance(data, (str, os.PathLike)):
            # If path is provided, load from file
            if os.path.isfile(data):
                self.data = np.load(data, allow_pickle=True)
            else:
                # Assume it's a directory with multiple files
                self.data = self._load_directory(data)
        else:
            # Direct numpy array or list
            self.data = np.asarray(data)
        
        # Create sequences
        self.sequences = self._create_sequences()
    
    def _load_directory(self, data_path: str) -> np.ndarray:
        """Load data from directory."""
        files = sorted([f for f in os.listdir(data_path) if f.endswith('.npy')])
        data_list = []
        for f in files:
            data_list.append(np.load(os.path.join(data_path, f), allow_pickle=True))
        return np.concatenate(data_list)
    
    def _create_sequences(self) -> list:
        """Create sequences from tokenized data."""
        sequences = []
        step = self.sequence_length - self.overlap
        
        for i in range(0, len(self.data) - self.sequence_length + 1, step):
            seq = self.data[i:i + self.sequence_length]
            sequences.append(seq)
        
        return sequences
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> dict:
        sequence = self.sequences[idx]
        
        # Convert to tensor
        input_ids = torch.tensor(sequence, dtype=torch.long)
        
        # Create attention mask (all ones for language modeling)
        attention_mask = torch.ones_like(input_ids)
        
        # Labels are the same as input_ids (shifted in the model)
        labels = input_ids.clone()
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


class DCLMDataModule(LightningDataModule):
    """
    DCLM DataModule for PyTorch Lightning.
    
    Handles tokenization, train/val/test splits, and DataLoader creation.
    """
    
    def __init__(
        self,
        data_dir: str,
        tokenizer_path: str,
        tokenizer_type: str = "sentencepiece",
        sequence_length: int = 2048,
        overlap: int = 0,
        train_split: float = 0.95,
        val_split: float = 0.025,
        test_split: float = 0.025,
        batch_size: int = 4,
        num_workers: int = 4,
        pin_memory: bool = True,
        persistent_workers: bool = True,
        shuffle: bool = True,
        seed: int = 42,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.tokenizer_path = tokenizer_path
        self.tokenizer_type = tokenizer_type
        self.sequence_length = sequence_length
        self.overlap = overlap
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers
        self.shuffle = shuffle
        self.seed = seed
        
        # Initialize tokenizer
        self.tokenizer = Tokenizer(tokenizer_path, tokenizer_type)
        
        # Datasets (will be initialized in setup)
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
    
    def setup(self, stage: Optional[str] = None):
        """Setup datasets for train/val/test."""
        # Load and tokenize data if needed
        data_path = os.path.join(self.data_dir, "tokenized_data.npy")
        
        if not os.path.exists(data_path):
            # Tokenize raw data
            self._tokenize_data()
        
        # Load tokenized data
        all_data = np.load(data_path, allow_pickle=True)
        
        # Split data
        n_total = len(all_data)
        n_train = int(n_total * self.train_split)
        n_val = int(n_total * self.val_split)
        
        train_data = all_data[:n_train]
        val_data = all_data[n_train:n_train + n_val]
        test_data = all_data[n_train + n_val:]
        
        # Create datasets
        self.train_dataset = LanguageModelDataset(
            train_data,
            self.tokenizer,
            self.sequence_length,
            self.overlap,
        )
        self.val_dataset = LanguageModelDataset(
            val_data,
            self.tokenizer,
            self.sequence_length,
            self.overlap,
        )
        self.test_dataset = LanguageModelDataset(
            test_data,
            self.tokenizer,
            self.sequence_length,
            self.overlap,
        )
        
        # Log statistics
        self._log_statistics()
    
    def _tokenize_data(self):
        """Tokenize raw text data."""
        # This is a placeholder - implement based on your data format
        # For now, assume data is already tokenized
        pass
    
    def _log_statistics(self):
        """Log dataset statistics."""
        if self.train_dataset is not None:
            n_train = len(self.train_dataset)
            n_val = len(self.val_dataset)
            n_test = len(self.test_dataset)
            
            # Calculate effective tokens
            train_tokens = n_train * self.sequence_length
            val_tokens = n_val * self.sequence_length
            test_tokens = n_test * self.sequence_length
            
            print(f"Dataset Statistics:")
            print(f"  Train sequences: {n_train:,}")
            print(f"  Val sequences: {n_val:,}")
            print(f"  Test sequences: {n_test:,}")
            print(f"  Train tokens: {train_tokens:,}")
            print(f"  Val tokens: {val_tokens:,}")
            print(f"  Test tokens: {test_tokens:,}")
            print(f"  Sequence length: {self.sequence_length}")
            print(f"  Batch size: {self.batch_size}")
    
    def train_dataloader(self) -> DataLoader:
        """Create training DataLoader."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
        )
    
    def val_dataloader(self) -> DataLoader:
        """Create validation DataLoader."""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
        )
    
    def test_dataloader(self) -> DataLoader:
        """Create test DataLoader."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
        )

