#!/bin/bash

# One-click test script for D-code sssp.cpp - Test 7

set -e

CONTAINER_NAME="sssp-test"
N=10000000
M=100000000
SEED=42
OUTPUT="/tmp/output.bin"

echo "========================================"
echo "  SSSP Test 7: N=$N, M=$M"
echo "========================================"
echo ""

# Copy source files to container
echo "[1/5] Copying source files to container..."
hpcgame cp sssp.cpp ${CONTAINER_NAME}:/partition-data/
echo "✓ Files copied"
echo ""

# Remove old binary to ensure fresh compilation
echo "[2/5] Removing old binary..."
hpcgame exec ${CONTAINER_NAME} bash -c "cd /partition-data && rm -f sssp"
echo "✓ Old binary removed"
echo ""

# Compile in container
echo "[3/5] Compiling in container..."
hpcgame exec ${CONTAINER_NAME} bash -c "
    cd /partition-data && \
    g++ -O3 -std=c++20 -flto -march=native -fopenmp -pthread -o sssp main.cpp sssp.cpp
"
echo "✓ Compilation successful"
echo ""

# Run tests
echo "[4/5] Running tests..."
echo ""
hpcgame exec ${CONTAINER_NAME} bash -c "
    export OMP_NUM_THREADS=16
    export OMP_PLACES=cores
    export OMP_PROC_BIND=close
    cd /partition-data
    echo '--- Test Run Results ---'
    for i in 1 2 3 4 5; do
        ./sssp $N $M $SEED $OUTPUT 2>&1 | grep 'Time:'
    done
"
echo ""

# Summary
echo "[5/5] Test completed"
echo ""
echo "========================================"
echo "  To connect to container:"
echo "  hpcgame shell $CONTAINER_NAME"
echo "========================================"
