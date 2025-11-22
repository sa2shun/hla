"""
ABCI environment utilities
"""
import os
from pathlib import Path


def get_abci_data_dir() -> str:
    """Get ABCI data directory path."""
    # Check for ABCI-specific environment variables
    if "SGE_LOCALDIR" in os.environ:
        return os.path.join(os.environ["SGE_LOCALDIR"], "data")
    elif "GROUP" in os.environ:
        # ABCI group storage
        return f"/groups/{os.environ['GROUP']}/data"
    else:
        # Default local path
        return "data"


def get_abci_output_dir() -> str:
    """Get ABCI output directory path."""
    if "SGE_LOCALDIR" in os.environ:
        return os.path.join(os.environ["SGE_LOCALDIR"], "outputs")
    elif "GROUP" in os.environ:
        return f"/groups/{os.environ['GROUP']}/outputs"
    else:
        return "logs"


def setup_abci_environment():
    """Setup ABCI environment variables and paths."""
    # Set CUDA visible devices if not set
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        # ABCI typically uses all GPUs
        os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
    
    # Set PyTorch distributed backend
    os.environ.setdefault("TORCH_DISTRIBUTED_BACKEND", "nccl")
    
    # Create necessary directories
    data_dir = get_abci_data_dir()
    output_dir = get_abci_output_dir()
    
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    return data_dir, output_dir

