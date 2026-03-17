#!/bin/bash
#SBATCH --job-name=multi_asset_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/home/%u/projects/crypto_forecaster/logs/%j.out
#SBATCH --error=/home/%u/projects/crypto_forecaster/logs/%j.err

source /home/$USER/venvs/crypto_forecaster/bin/activate
cd /home/$USER/projects/crypto_forecaster

echo "Node:    $(hostname)"
echo "GPUs:    $CUDA_VISIBLE_DEVICES"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__, "CUDA:", torch.cuda.is_available())')"

# Default: train on all asset classes at daily horizon
# Override with: sbatch train_multi_asset.slurm --horizon 1hr --epochs 200
python -u src/train_multi_asset.py "$@"
