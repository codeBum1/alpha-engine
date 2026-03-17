import os, platform
import torch

print("OK: crypto_forecaster isolated project")
print("PWD:", os.getcwd())
print("Python:", platform.python_version())
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("DONE")

