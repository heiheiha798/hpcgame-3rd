#!/usr/bin/env python3

"""Test script to compare baseline.py and prefill.py outputs on 100 prompts"""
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

    # Use 100 prompts like interact.py
    N = 100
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
        baseline_outputs.append(float(line))

    print(f"\nReceived {len(baseline_outputs)} outputs")
    print(f"baseline total time: {time.time() - start:.2f}s")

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
        prefill_outputs.append(float(line))

    print(f"\nReceived {len(prefill_outputs)} outputs")
    print(f"prefill total time: {time.time() - start:.2f}s")

    # Clean up
    proc2.terminate()
    try:
        proc2.wait(timeout=1)
    except subprocess.TimeoutExpired:
        proc2.kill()

    # Comparison
    print("\n" + "=" * 60)
    print("COMPARISON (100 prompts)")
    print("=" * 60)
    
    max_abs_diff = 0
    max_rel_error = 0
    errors_over_threshold = []
    
    for i, (baseline_val, prefill_val) in enumerate(zip(baseline_outputs, prefill_outputs)):
        abs_diff = abs(baseline_val - prefill_val)
        rel_error = abs_diff / abs(baseline_val) if abs(baseline_val) > 1e-3 else abs_diff
        
        max_abs_diff = max(max_abs_diff, abs_diff)
        max_rel_error = max(max_rel_error, rel_error)
        
        # Check if exceeds threshold
        if abs(baseline_val) > 1e-3:
            if rel_error > 0.05:
                errors_over_threshold.append((i, baseline_val, prefill_val, abs_diff, rel_error))
        else:
            if abs_diff > 0.01:
                errors_over_threshold.append((i, baseline_val, prefill_val, abs_diff, rel_error))
    
    print(f"Max absolute difference: {max_abs_diff:.6f}")
    print(f"Max relative error: {max_rel_error:.4%}")
    print(f"Errors exceeding threshold: {len(errors_over_threshold)}")
    
    if errors_over_threshold:
        print("\nPrompts exceeding error threshold:")
        for i, baseline_val, prefill_val, abs_diff, rel_error in errors_over_threshold[:10]:  # Show first 10
            print(f"  Prompt {i}: baseline={baseline_val:.6f}, prefill={prefill_val:.6f}, diff={abs_diff:.6f}, rel={rel_error:.4%}")
    
    if len(errors_over_threshold) == 0:
        print("\n✓ All losses within acceptable tolerance!")
    else:
        print(f"\n✗ {len(errors_over_threshold)} losses exceed tolerance")

    return baseline_outputs, prefill_outputs

if __name__ == "__main__":
    main()
