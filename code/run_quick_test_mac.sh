#!/bin/bash
# Quick test for Mac M-series with MPS

echo "=========================================="
echo "AdaCoalition Quick Test (Mac M-series)"
echo "=========================================="

# Check Python and PyTorch
echo "Checking PyTorch and MPS availability..."
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'MPS available: {torch.backends.mps.is_available()}'); print(f'MPS built: {torch.backends.mps.is_built()}')"

echo ""
echo "Running quick tests with reduced task count..."
echo ""

# Education domain
echo "1/3: Education domain..."
python3 experiments/run_education.py

echo ""
# Science domain
echo "2/3: Science domain..."
python3 experiments/run_science.py

echo ""
# Talent domain
echo "3/3: Talent domain..."
python3 experiments/run_talent.py

echo ""
echo "=========================================="
echo "Quick test completed!"
echo "Results saved to ../artifacts/"
echo "=========================================="
