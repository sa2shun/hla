#!/bin/bash
# ABCI submission script for training
# Usage: pjsub abci_submit.sh

#PJM -L "rscunit=abci"
#PJM -L "rscgrp=abci-h200"
#PJM -L "node=1"
#PJM -L "elapse=24:00:00"
#PJM -j
#PJM -o logs/abci_output.log
#PJM -e logs/abci_error.log

# Set environment
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TORCH_DISTRIBUTED_BACKEND=nccl

# Activate Python environment (adjust path as needed)
source /path/to/venv/bin/activate

# Change to project directory
cd /path/to/retnet-exp

# Run training
python scripts/train.py \
    --config configs/transformer_1.3B.yaml \
    --data_config configs/dclm_dataset.yaml \
    --output_dir logs \
    --name transformer_1.3B

