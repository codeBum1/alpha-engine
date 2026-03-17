#!/bin/bash
#SBATCH --job-name=crypto_train_cpu
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=/home/%u/projects/crypto_forecaster/logs/%j.out
#SBATCH --error=/home/%u/projects/crypto_forecaster/logs/%j.err

source /home/$USER/venvs/crypto_forecaster/bin/activate
cd /home/$USER/projects/crypto_forecaster

echo "Node: $(hostname)  CPUs: $SLURM_CPUS_PER_TASK"
python -u src/train_pipeline.py "$@"
