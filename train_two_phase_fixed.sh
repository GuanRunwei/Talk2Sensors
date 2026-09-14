#!/bin/bash

# Training script for two_phase_clip_lidar_radar_cam with fixed Phase 2 implementation
# This script trains the model using the corrected FUTR3D attention mechanism

set -e  # Exit on any error

# Configuration
CONFIG="plugin/futr3d/configs/prompt_cam_lidar_radar/two_phase_clip_lidar_radar_cam.py"
WORK_DIR="work_dirs/two_phase_clip_lidar_radar_cam_fixed"
SEED=0
NUM_GPUS=4
MASTER_PORT=29507

echo "Starting training with fixed Phase 2 implementation..."
echo "Config: $CONFIG"
echo "Work directory: $WORK_DIR"
echo "Number of GPUs: $NUM_GPUS"
echo "Master port: $MASTER_PORT"
echo "Seed: $SEED"

# Create work directory if it doesn't exist
mkdir -p "$WORK_DIR"

# Set PYTHONPATH to include current directory
export PYTHONPATH="$(pwd)":$PYTHONPATH

# Run training with distributed launch
/home/guanrunwei/anaconda3/envs/futr3d/bin/python -m torch.distributed.launch \
    --nproc_per_node=$NUM_GPUS \
    --master_port=$MASTER_PORT \
    tools/train.py \
    $CONFIG \
    --work-dir $WORK_DIR \
    --seed $SEED \
    --launcher pytorch

echo "Training completed! Check $WORK_DIR for results and checkpoints."