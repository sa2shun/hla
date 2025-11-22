#!/usr/bin/env python3
"""
Training script for language models.
Supports Transformer, RetNet, HGRN, DeltaNet, and Gated DeltaNet.
"""
import argparse
import os
import yaml
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger

from src.models import (
    TransformerLM,
    RetNetLM,
    HGRNLM,
    DeltaNetLM,
    GatedDeltaNetLM,
)
from src.modules import LanguageModelModule
from src.datamodules import DCLMDataModule
from src.utils.abci_env import setup_abci_environment


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def create_model(model_config: dict) -> torch.nn.Module:
    """Create model based on configuration."""
    model_name = model_config["name"]
    
    common_args = {
        "vocab_size": model_config["vocab_size"],
        "hidden_size": model_config["hidden_size"],
        "num_layers": model_config["num_layers"],
        "num_heads": model_config["num_heads"],
        "ffn_size": model_config["ffn_size"],
        "max_seq_length": model_config["max_seq_length"],
        "dropout": model_config.get("dropout", 0.1),
        "layer_norm_eps": model_config.get("layer_norm_eps", 1e-5),
        "use_bias": model_config.get("use_bias", False),
    }
    
    if model_name == "transformer":
        model = TransformerLM(**common_args)
    elif model_name == "retnet":
        model = RetNetLM(
            **common_args,
            retention_heads=model_config.get("retention_heads", common_args["num_heads"]),
            chunk_size=model_config.get("chunk_size", 512),
            use_gate=model_config.get("use_gate", True),
            gate_fn=model_config.get("gate_fn", "swish"),
        )
    elif model_name == "hgrn":
        model = HGRNLM(
            **common_args,
            retention_heads=model_config.get("retention_heads", common_args["num_heads"]),
            chunk_size=model_config.get("chunk_size", 512),
            use_gate=model_config.get("use_gate", True),
            gate_fn=model_config.get("gate_fn", "swish"),
        )
    elif model_name == "deltanet":
        model = DeltaNetLM(
            **common_args,
            retention_heads=model_config.get("retention_heads", common_args["num_heads"]),
            chunk_size=model_config.get("chunk_size", 512),
            use_gate=model_config.get("use_gate", False),
            delta_alpha=model_config.get("delta_alpha", 0.5),
        )
    elif model_name == "gated_deltanet":
        model = GatedDeltaNetLM(
            **common_args,
            retention_heads=model_config.get("retention_heads", common_args["num_heads"]),
            chunk_size=model_config.get("chunk_size", 512),
            use_gate=model_config.get("use_gate", True),
            gate_fn=model_config.get("gate_fn", "swish"),
            delta_alpha=model_config.get("delta_alpha", 0.5),
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    
    return model


def main():
    parser = argparse.ArgumentParser(description="Train language model")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to model configuration YAML file",
    )
    parser.add_argument(
        "--data_config",
        type=str,
        required=True,
        help="Path to dataset configuration YAML file",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="logs",
        help="Output directory for logs and checkpoints",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Experiment name (default: model name from config)",
    )
    
    args = parser.parse_args()
    
    # Load configurations
    model_config = load_config(args.config)
    data_config = load_config(args.data_config)
    
    # Setup ABCI environment if needed
    data_dir, output_dir = setup_abci_environment()
    if args.output_dir == "logs":
        args.output_dir = output_dir
    
    # Create model
    model = create_model(model_config["model"])
    
    # Create Lightning module
    lm_module = LanguageModelModule(
        model=model,
        vocab_size=model_config["model"]["vocab_size"],
        learning_rate=model_config["training"]["learning_rate"],
        weight_decay=model_config["training"]["weight_decay"],
        warmup_steps=model_config["training"]["warmup_steps"],
        max_steps=model_config["training"]["max_steps"],
        lr_scheduler=model_config["training"]["lr_scheduler"],
        max_grad_norm=model_config["training"]["max_grad_norm"],
    )
    
    # Create data module
    data_module = DCLMDataModule(
        data_dir=data_config["dataset"]["data_dir"],
        tokenizer_path=data_config["dataset"]["tokenizer_path"],
        tokenizer_type=data_config["dataset"]["tokenizer_type"],
        sequence_length=data_config["dataset"]["sequence_length"],
        overlap=data_config["dataset"]["overlap"],
        train_split=data_config["dataset"]["train_split"],
        val_split=data_config["dataset"]["val_split"],
        test_split=data_config["dataset"]["test_split"],
        batch_size=model_config["training"]["batch_size"],
        num_workers=data_config["dataset"]["num_workers"],
        pin_memory=data_config["dataset"]["pin_memory"],
        persistent_workers=data_config["dataset"]["persistent_workers"],
        shuffle=data_config["dataset"]["shuffle"],
        seed=data_config["dataset"]["seed"],
    )
    
    # Experiment name
    exp_name = args.name or model_config["model"]["name"]
    
    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(args.output_dir, exp_name, "checkpoints"),
        filename="{epoch}-{val_loss:.3f}",
        monitor=model_config["training"]["monitor"],
        mode="min",
        save_top_k=model_config["training"]["save_top_k"],
        save_last=True,
    )
    
    lr_monitor = LearningRateMonitor(logging_interval="step")
    
    # Logger
    logger = TensorBoardLogger(
        save_dir=args.output_dir,
        name=exp_name,
    )
    
    # Trainer
    trainer = Trainer(
        max_steps=model_config["training"]["max_steps"],
        accelerator="gpu",
        devices=model_config["distributed"]["devices"],
        num_nodes=model_config["distributed"]["num_nodes"],
        strategy=model_config["distributed"]["strategy"],
        precision=model_config["training"]["precision"],
        gradient_clip_val=model_config["training"]["max_grad_norm"],
        log_every_n_steps=model_config["training"]["log_every_n_steps"],
        val_check_interval=model_config["training"]["val_check_interval"],
        callbacks=[checkpoint_callback, lr_monitor],
        logger=logger,
        resume_from_checkpoint=args.resume,
    )
    
    # Train
    trainer.fit(lm_module, data_module)
    
    # Test
    trainer.test(lm_module, data_module)


if __name__ == "__main__":
    main()

