"""
echo '["hello world", "test input"]' | python3  baseline.py --model models
Loading checkpoint shards: 100%|██████████████████| 17/17 [00:08<00:00,  2.01it/s]
Some parameters are on the meta device because they were offloaded to the cpu.
ready
7.873014450073242
9.013404846191406
"""

import time
import json
import torch
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM

parser = argparse.ArgumentParser(description='Prefiller')
parser.add_argument('--model', help='Model Path', required=True)
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(
    args.model,
    use_cache=False,
    device_map='auto',
    dtype=torch.bfloat16,
)

print('ready', flush=True)
text = json.loads(input())
for t in text:
    input_dict = tokenizer(t, return_tensors="pt")
    input_dict = {k: v.cuda() for k, v in input_dict.items()}
    with torch.no_grad():
        loss = model(**input_dict, labels=input_dict["input_ids"]).loss
    print(loss.item(), flush=True)
