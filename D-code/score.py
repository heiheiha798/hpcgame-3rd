#!/usr/bin/env python3
"""
SSSP Scoring Script
Auto-run all 7 test cases and calculate scores
"""

import subprocess
import re
import os

os.environ['OMP_NUM_THREADS'] = '16'
os.environ['OMP_PLACES'] = 'cores'
os.environ['OMP_PROC_BIND'] = 'close'

# Test cases: (name, n, m, base_score, perf_score, limit, goal)
tests = [
    ("Test1", 100000, 200000, 10, 10, 0.03, 0.005),
    ("Test2", 100000, 10000000, 5, 15, 1, 0.06),
    ("Test3", 1000000, 200000000, 5, 5, 20, 1.2),
    ("Test4", 1000000, 1000000000, 5, 5, 100, 5.5),
    ("Test5", 10000000, 10000000, 0, 10, 2, 0.2),
    ("Test6", 10000000, 20000000, 0, 15, 5, 0.35),
    ("Test7", 10000000, 100000000, 0, 15, 17, 1.4),
]

def run_test(name, n, m):
    """Run a single test and return the execution time"""
    output_file = f"/tmp/output_{name}.bin"
    cmd = ["./sssp", str(n), str(m), "42", output_file]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        output = result.stderr

        # Extract time from output
        match = re.search(r'Time:\s+([\d.]+)\s+seconds', output)
        if match:
            return float(match.group(1))
        else:
            print(f"  ERROR: Could not extract time from output")
            print(f"  Output: {output}")
            return None
    except subprocess.TimeoutExpired:
        print(f"  ERROR: Test timed out")
        return None
    except Exception as e:
        print(f"  ERROR: {e}")
        return None

def main():
    print("=" * 40)
    print("  SSSP Scoring Script")
    print("=" * 40)
    print()

    total_score = 0

    for name, n, m, base, perf, limit, goal in tests:
        print(f"Running {name}: n={n}, m={m}")

        time = run_test(name, n, m)

        if time is None:
            print("  FAILED\n")
            continue

        # Calculate ratio and score
        ratio = min(goal / time, 1.0)
        score = base + perf * ratio
        total_score += score

        # Check if within limit
        within_limit = "PASS" if time <= limit else f"FAIL (exceeds {limit}s limit)"

        perf_earned = perf * ratio

        print(f"  Time: {time:.6f}s (goal: {goal:.3f}s, limit: {limit:.1f}s) [{within_limit}]")
        print(f"  Ratio: {ratio:.4f}")
        print(f"  Score: {score:.2f} (base: {base} + perf: {perf_earned:.2f})")
        print()

    print("=" * 40)
    print(f"  Total Score: {total_score:.2f} / 100")
    print("=" * 40)
    print()
    print("Note: This score assumes all outputs are correct.")
    print("      Actual score may vary based on correctness verification.")

if __name__ == "__main__":
    main()
