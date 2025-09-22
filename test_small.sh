#!/bin/bash

echo "DASP Small Matrix Test - 1024 x 2048, 50% sparsity"
echo "=================================================="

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
./benchmark_fixed_size 1024 2048 1 7 50

echo ""
echo "Test completed!"

