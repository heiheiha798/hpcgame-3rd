#!/usr/bin/env python3

"""
nsys profile -o prefill_profile --force-overwrite true --trace-fork-before-exec=true python3 test_interact.py
"""

"""Simple test script to interact with prefill.py, aligned with interact.py logic"""
import subprocess
import sys
import json
import time
import random
from transformers import AutoTokenizer
from datasets import load_dataset

MODEL_PATH = "/data/home/tianjianyang/code/hpc/models"
DATASET_PATH = "/data/home/tianjianyang/code/hpc/datasets"

def main():
    random.seed(42) # Same seed as interact.py
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    print("Loading dataset...")
    dataset = load_dataset(DATASET_PATH)["train"]

    print(f"Dataset size: {len(dataset)} examples")

    # Take N random examples (same as interact.py logic)
    N = 100  # Same as interact.py
    text_input = []
    while True:
        messages = random.choice(dataset)["messages"]
        try:
            input_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            if len(input_text) < 2048:  # Skip overly long inputs
                text_input.append(input_text)
            if len(text_input) >= N:  # Stop when we have enough
                break
        except Exception as e:
            print(f"Error processing example: {e}")
            continue

    print(f"Selected {len(text_input)} valid inputs")

    # Run prefill.py
    print("Starting prefill.py...")
    proc = subprocess.Popen(
        [sys.executable, "/data/home/tianjianyang/code/hpc/prefill.py", "--model", MODEL_PATH],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    # Wait for ready signal
    print("Waiting for 'ready' signal...")
    while True:
        line = proc.stdout.readline()
        if not line:
            print("No output from prefill.py")
            print("stderr:", proc.stderr.read())
            return
        line = line.rstrip()
        print(f"prefill.py output: {line}")
        if line == "ready":
            break

    # Send input
    print("Sending inputs...")
    start = time.time()
    input_data = json.dumps(text_input)
    proc.stdin.write(f"{input_data}\n")
    proc.stdin.flush()

    # Read outputs
    print("Reading outputs...")
    outputs = []
    for i in range(len(text_input)):
        line = proc.stdout.readline()
        if not line:
            print(f"Unexpected end of output after {i} lines")
            print("stderr:", proc.stderr.read())
            break
        line = line.rstrip()
        print(f"Output {i}: {line}")
        outputs.append(line)

    print(f"\nReceived {len(outputs)} outputs")
    print(f"total time: {time.time() - start}")

    # Clean up
    proc.terminate()
    try:
        proc.wait(timeout=1)
    except subprocess.TimeoutExpired:
        proc.kill()

    return outputs

if __name__ == "__main__":
    main()
