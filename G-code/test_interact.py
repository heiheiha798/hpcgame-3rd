#!/usr/bin/env python3

"""
nsys profile -o prefill_profile --force-overwrite true --trace-fork-before-exec=true python3 test_interact.py
"""

"""Simple test script to interact with prefill.py"""
import subprocess
import sys
import json
import time
from transformers import AutoTokenizer
from datasets import load_dataset

MODEL_PATH = "/data/home/tianjianyang/code/hpc/models"
DATASET_PATH = "/data/home/tianjianyang/code/hpc/datasets"

def main():
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    print("Loading dataset...")
    dataset = load_dataset(DATASET_PATH)["train"]

    print(f"Dataset size: {len(dataset)} examples")

    # Take first 100 examples
    text_input = []
    for i in range(200):  # Try more to get 100 valid inputs
        messages = dataset[i]["messages"]
        try:
            input_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            if len(input_text) < 2048:  # Skip overly long inputs
                text_input.append(input_text)
            if len(text_input) >= 100:  # Stop when we have enough
                break
        except Exception as e:
            print(f"Error processing example {i}: {e}")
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

    # Clean up
    proc.terminate()
    try:
        proc.wait(timeout=1)
    except subprocess.TimeoutExpired:
        proc.kill()

    return outputs

if __name__ == "__main__":
    main()
