#!/bin/bash

echo "DASP Single Test - 8192 x 29568, 50% sparsity"
echo "=============================================="

# ±‡“Î
make benchmark_fixed_size

if [ $? -ne 0 ]; then
    echo "Compilation failed!"
    exit 1
fi

echo "Compilation successful!"
echo ""

# ‘À––≤‚ ‘
echo "Running benchmark..."
./benchmark_fixed_size 8192 29568 1 7 50

echo ""
echo "Test completed!"

