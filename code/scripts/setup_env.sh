#!/bin/bash
# Setup environment for AdaCoalition experiments

echo "========================================"
echo "AdaCoalition Environment Setup"
echo "========================================"

# Check Python version
echo ""
echo "Checking Python version..."
python --version

if [ $? -ne 0 ]; then
    echo "Error: Python not found. Please install Python 3.8 or higher."
    exit 1
fi

# Create virtual environment (optional)
echo ""
echo "Creating virtual environment..."
python -m venv venv

echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

if [ $? -ne 0 ]; then
    echo "Error: Failed to install dependencies."
    exit 1
fi

# Create necessary directories
echo ""
echo "Creating directories..."
mkdir -p ./data/ednet
mkdir -p ./data/aibs
mkdir -p ./data/resume
mkdir -p ./artifacts

echo ""
echo "========================================"
echo "Setup complete!"
echo "========================================"
echo ""
echo "Next steps:"
echo "1. Download datasets: ./scripts/download_datasets.sh"
echo "2. Run experiments: python experiments/run_education.py"
echo ""
echo "To activate the virtual environment in the future:"
echo "  source venv/bin/activate"
