#!/bin/bash

# SSSP Test All Script - Run all 7 test cases in container and calculate scores
# Usage: ./test_all.sh <container_name>

set -e

CONTAINER_NAME="${1:-sssp-test}"

echo "========================================"
echo "  SSSP Test All - 7 Test Cases"
echo "  Container: $CONTAINER_NAME"
echo "========================================"
echo ""

# Copy source files to container
echo "[1/3] Copying source files to container..."
hpcgame cp sssp.cpp ${CONTAINER_NAME}:/partition-data/
echo "✓ Files copied"
echo ""

# Remove old binary to ensure fresh compilation
echo "[2/3] Recompiling..."
hpcgame exec ${CONTAINER_NAME} bash -c "cd /partition-data && rm -f sssp && g++ -O3 -std=c++20 -flto -march=native -fopenmp -pthread -o sssp main.cpp sssp.cpp"
echo "✓ Compilation successful"
echo ""

echo "[3/3] Running tests..."
echo ""

# Array of test cases: name n m base_score perf_score limit goal
# Format: "name|n|m|base_score|perf_score|limit|goal"
declare -a tests=(
    "Test1|100000|200000|10|10|0.03|0.005"
    "Test2|100000|10000000|5|15|1|0.06"
    "Test3|1000000|200000000|5|5|20|1.2"
    "Test4|1000000|1000000000|5|5|100|5.5"
    "Test5|10000000|10000000|0|10|2|0.2"
    "Test6|10000000|20000000|0|15|5|0.35"
    "Test7|10000000|100000000|0|15|17|1.4"
)

total_score=0

for test in "${tests[@]}"; do
    IFS='|' read -r name n m base perf limit goal <<< "$test"

    echo "Running $name: n=$n, m=$m"

    # Run the test in container and capture time
    output=$(hpcgame exec ${CONTAINER_NAME} bash -c "
        export OMP_NUM_THREADS=16
        export OMP_PLACES=cores
        export OMP_PROC_BIND=close
        cd /partition-data
        ./sssp $n $m 42 /tmp/output_${name}.bin 2>&1
    " | grep "Time:" | tail -1)

    time=$(echo "$output" | grep -oP 'Time: \K[\d.]+')

    if [ -z "$time" ]; then
        echo "  ERROR: Failed to run test"
        echo ""
        continue
    fi

    # Calculate ratio and score
    ratio=$(echo "$goal / $time" | bc -l)
    if (( $(echo "$ratio > 1" | bc -l) )); then
        ratio=1
    fi

    score=$(echo "$base + $perf * $ratio" | bc -l)
    total_score=$(echo "$total_score + $score" | bc -l)

    # Check if within limit
    within_limit="PASS"
    if (( $(echo "$time > $limit" | bc -l) )); then
        within_limit="FAIL (exceeds ${limit}s limit)"
    fi

    perf_earned=$(echo "$perf * $ratio" | bc -l)

    printf "  Time: %.6fs (goal: %.3fs, limit: %.1fs) [%s]\n" "$time" "$goal" "$limit" "$within_limit"
    printf "  Ratio: %.4f\n" "$ratio"
    printf "  Score: %.2f / %.1f (base: %d + perf: %.2f)\n\n" "$score" "$((base + perf))" "$base" "$perf_earned"
done

echo "========================================"
printf "  Total Score: %.2f / 100\n" "$total_score"
echo "========================================"
echo ""
echo "Note: This score assumes all outputs are correct."
echo "      Actual score may vary based on correctness verification."
