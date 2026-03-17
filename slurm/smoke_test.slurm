#!/bin/bash
#SBATCH --job-name=crypto_smoke
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=/home/%u/projects/crypto_forecaster/logs/%j.out
#SBATCH --error=/home/%u/projects/crypto_forecaster/logs/%j.err

source /home/$USER/venvs/crypto_forecaster/bin/activate
cd /home/$USER/projects/crypto_forecaster

python -u src/smoke_test.py

