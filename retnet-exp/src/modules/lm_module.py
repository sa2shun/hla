"""
LightningModule for Language Models
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning import LightningModule
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, ConstantLR

from src.utils.metrics import compute_perplexity


class LanguageModelModule(LightningModule):
    """
    Common LightningModule for all language models.
    
    Supports Transformer, RetNet, HGRN, DeltaNet, and Gated DeltaNet.
    """
    
    def __init__(
        self,
        model: nn.Module,
        vocab_size: int,
        learning_rate: float = 6e-4,
        weight_decay: float = 0.1,
        warmup_steps: int = 2000,
        max_steps: int = 100000,
        lr_scheduler: str = "cosine",
        max_grad_norm: float = 1.0,
    ):
        super().__init__()
        self.model = model
        self.vocab_size = vocab_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.lr_scheduler = lr_scheduler
        self.max_grad_norm = max_grad_norm
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss(ignore_index=-100)
        
        # Save hyperparameters
        self.save_hyperparameters(ignore=["model"])
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """Forward pass."""
        return self.model(input_ids, attention_mask)
    
    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        """Training step."""
        input_ids = batch["input_ids"]
        labels = batch["labels"]
        
        # Forward pass
        logits = self(input_ids, attention_mask=None)
        
        # Compute loss
        # Shift labels for next token prediction
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        loss = self.criterion(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        
        # Compute perplexity
        ppl = compute_perplexity(loss)
        
        # Log metrics
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_ppl", ppl, on_step=True, on_epoch=True, prog_bar=True)
        self.log("learning_rate", self.optimizers().param_groups[0]["lr"], on_step=True)
        
        return loss
    
    def validation_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        """Validation step."""
        input_ids = batch["input_ids"]
        labels = batch["labels"]
        
        # Forward pass
        logits = self(input_ids, attention_mask=None)
        
        # Compute loss
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        loss = self.criterion(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        
        # Compute perplexity
        ppl = compute_perplexity(loss)
        
        # Log metrics
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_ppl", ppl, on_step=False, on_epoch=True, prog_bar=True)
        
        return loss
    
    def test_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        """Test step."""
        input_ids = batch["input_ids"]
        labels = batch["labels"]
        
        # Forward pass
        logits = self(input_ids, attention_mask=None)
        
        # Compute loss
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        loss = self.criterion(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        
        # Compute perplexity
        ppl = compute_perplexity(loss)
        
        # Log metrics
        self.log("test_loss", loss, on_step=False, on_epoch=True)
        self.log("test_ppl", ppl, on_step=False, on_epoch=True)
        
        return loss
    
    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler."""
        # Optimizer
        optimizer = AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.95),
        )
        
        # Learning rate scheduler
        if self.lr_scheduler == "cosine":
            # Warmup + Cosine annealing
            warmup_scheduler = LinearLR(
                optimizer,
                start_factor=0.1,
                end_factor=1.0,
                total_iters=self.warmup_steps,
            )
            cosine_scheduler = CosineAnnealingLR(
                optimizer,
                T_max=self.max_steps - self.warmup_steps,
                eta_min=self.learning_rate * 0.1,
            )
            scheduler = SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[self.warmup_steps],
            )
        elif self.lr_scheduler == "linear":
            # Warmup + Linear decay
            warmup_scheduler = LinearLR(
                optimizer,
                start_factor=0.1,
                end_factor=1.0,
                total_iters=self.warmup_steps,
            )
            linear_scheduler = LinearLR(
                optimizer,
                start_factor=1.0,
                end_factor=0.1,
                total_iters=self.max_steps - self.warmup_steps,
            )
            scheduler = SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, linear_scheduler],
                milestones=[self.warmup_steps],
            )
        else:
            # Constant learning rate (no scheduler)
            scheduler = ConstantLR(optimizer, factor=1.0)
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
    
    def on_before_optimizer_step(self, optimizer):
        """Gradient clipping."""
        if self.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.parameters(),
                self.max_grad_norm,
            )

