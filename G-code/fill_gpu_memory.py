"""
GPU Memory Filler - Load deepseek-moe-16b-base to simulate ~48GB GPU memory limit
Run this before testing prefill.py to simulate memory constraint
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

print("Loading deepseek-moe-16b-base to fill GPU memory...")
print("This will simulate the 48GB limit for Qwen3-32B testing")

model_path = "/data/models/deepseek-ai/deepseek-moe-16b-base/"

# Load model to GPU
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map='auto',
)

print(f"Model loaded. GPU memory usage:")
torch.cuda.memory_summary()

print("\nGPU memory filled. Script hanging to keep model in GPU memory.")
print("Press Ctrl+C to exit and free the memory.")

try:
    import time
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("\nExiting and freeing GPU memory...")
