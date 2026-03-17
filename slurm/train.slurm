#!/bin/bash
#SBATCH --job-name=crypto_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=/home/%u/projects/crypto_forecaster/logs/%j.out
#SBATCH --error=/home/%u/projects/crypto_forecaster/logs/%j.err

# ── If the cluster GPU partition is named differently, change the two lines:
#   #SBATCH --partition=gpu       (common: gpu, dgx, a100, v100, gpu_p100, ...)
#   #SBATCH --gres=gpu:1          (or gpu:a100:1, gpu:v100:1, etc.)
# To fall back to CPU-only, switch partition back to "normal" and remove --gres.

source /home/$USER/venvs/crypto_forecaster/bin/activate
cd /home/$USER/projects/crypto_forecaster

echo "Node:    $(hostname)"
echo "GPUs:    $CUDA_VISIBLE_DEVICES"
echo "CPUs:    $SLURM_CPUS_PER_TASK"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__, "CUDA:", torch.cuda.is_available())')"

# Pass --asset, --years, --horizon to override defaults, e.g.:
#   sbatch train.slurm --asset BTC-USD --years 5 --horizon 14
python -u src/train_pipeline.py "$@"
