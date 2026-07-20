import os
import sys
import torch

# 1. Map out the path containing torchcodec shared libraries
codec_dir = "/home/roboter/miniconda3/envs/lerobot-12/lib/python3.12/site-packages/torchcodec"

print("--- EXAMINING DETECTED LIBRARIES ---")
available_libs = [f for f in os.listdir(codec_dir) if f.startswith("libtorchcodec")]
print(f"Found files: {available_libs}\n")

# 2. Force PyTorch's native library loader to trigger the hidden OS dynamic linker error
for lib in available_libs:
    full_path = os.path.join(codec_dir, lib)
    print(f"Attempting loader pass on: {lib}")
    try:
        torch.ops.load_library(full_path)
        print(f"-> SUCCESS: Successfully registered {lib}!\n")
    except Exception as e:
        print("-> FAILED WITH TRACKED SYSTEM OS ERROR:")
        print(f"{e}\n")
