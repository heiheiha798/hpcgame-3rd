#!/usr/bin/env python3

"""Test script to compare baseline.py outputs"""
import subprocess
import sys
import json

MODEL_PATH = "/data/home/tianjianyang/code/hpc/models"
DATASET_PATH = "/data/home/tianjianyang/code/hpc/datasets"

def main():
    from transformers import AutoTokenizer
    from datasets import load_dataset
    import random
    import time

    random.seed(42)
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    print("Loading dataset...")
    dataset = load_dataset(DATASET_PATH)["train"]

    # Use same 5 prompts for testing
    N = 5
    text_input = []
    while True:
        messages = random.choice(dataset)["messages"]
        try:
            input_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            if len(input_text) < 2048:
                text_input.append(input_text)
            if len(text_input) >= N:
                break
        except Exception as e:
            print(f"Error processing example: {e}")
            continue

    print(f"Selected {len(text_input)} valid inputs")

    # Run baseline.py
    print("\nRunning baseline.py...")
    proc = subprocess.Popen(
        [sys.executable, "/data/home/tianjianyang/code/hpc/baseline.py", "--model", MODEL_PATH],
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
            print("No output from baseline.py")
            print("stderr:", proc.stderr.read())
            return
        line = line.rstrip()
        print(f"baseline.py output: {line}")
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
    baseline_outputs = []
    for i in range(len(text_input)):
        line = proc.stdout.readline()
        if not line:
            print(f"Unexpected end of output after {i} lines")
            print("stderr:", proc.stderr.read())
            break
        line = line.rstrip()
        print(f"Output {i}: {line}")
        baseline_outputs.append(line)

    print(f"\nReceived {len(baseline_outputs)} outputs")
    print(f"total time: {time.time() - start}")

    # Clean up
    proc.terminate()
    try:
        proc.wait(timeout=1)
    except subprocess.TimeoutExpired:
        proc.kill()

    # Now run prefill.py with same inputs
    print("\n" + "=" * 60)
    print("Running prefill.py with same inputs...")
    print("=" * 60)

    proc2 = subprocess.Popen(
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
        line = proc2.stdout.readline()
        if not line:
            print("No output from prefill.py")
            print("stderr:", proc2.stderr.read())
            return
        line = line.rstrip()
        if line == "ready":
            break

    # Send input
    print("Sending inputs...")
    start = time.time()
    proc2.stdin.write(f"{input_data}\n")
    proc2.stdin.flush()

    # Read outputs
    print("Reading outputs...")
    prefill_outputs = []
    for i in range(len(text_input)):
        line = proc2.stdout.readline()
        if not line:
            print(f"Unexpected end of output after {i} lines")
            print("stderr:", proc2.stderr.read())
            break
        line = line.rstrip()
        print(f"Output {i}: {line}")
        prefill_outputs.append(line)

    print(f"\nReceived {len(prefill_outputs)} outputs")
    print(f"total time: {time.time() - start}")

    # Clean up
    proc2.terminate()
    try:
        proc2.wait(timeout=1)
    except subprocess.TimeoutExpired:
        proc2.kill()

    # Comparison
    print("\n" + "=" * 60)
    print("COMPARISON")
    print("=" * 60)
    for i, (baseline_val, prefill_val) in enumerate(zip(baseline_outputs, prefill_outputs)):
        baseline_float = float(baseline_val)
        prefill_float = float(prefill_val)
        diff = abs(baseline_float - prefill_float)
        rel_error = diff / baseline_float if baseline_float != 0 else float('inf')
        print(f"Prompt {i+1}:")
        print(f"  baseline: {baseline_float}")
        print(f"  prefill:  {prefill_float}")
        print(f"  diff:     {diff:.6f}")
        print(f"  rel_error: {rel_error:.6f}")
        print()

    return baseline_outputs, prefill_outputs

if __name__ == "__main__":
    main()
