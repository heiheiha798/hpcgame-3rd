import time
import json
import torch
import argparse
from transformers import AutoTokenizer, Qwen3ForCausalLM

parser = argparse.ArgumentParser()
parser.add_argument('--model', required=True)
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.model)

# 方案1：使用device_map='auto'但保持低内存加载
model = Qwen3ForCausalLM.from_pretrained(
    args.model,
    use_cache=False,
    device_map='auto',  # 让transformers自动优化
    dtype=torch.bfloat16,
)

print('ready', flush=True)
text = json.loads(input())
for t in text:
    input_dict = tokenizer(t, return_tensors="pt")
    input_dict = {k: v.cuda() for k, v in input_dict.items()}
    start = time.time()
    with torch.no_grad():
        loss = model(**input_dict, labels=input_dict["input_ids"]).loss
    print(f"{loss.item():.6f} (time: {time.time()-start:.3f}s)", flush=True)
