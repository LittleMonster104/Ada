#!/bin/bash
# Download datasets for AdaCoalition experiments

echo "========================================"
echo "AdaCoalition Dataset Download Script"
echo "========================================"

DATA_DIR="../data"
mkdir -p "$DATA_DIR"

echo ""
echo "1. EdNet-KT3 Dataset"
echo "--------------------"
echo "EdNet requires manual download from: http://bit.ly/ednet-kt3"
echo "Please download and extract to: $DATA_DIR/ednet/"
echo ""
read -p "Press Enter when EdNet is ready, or Ctrl+C to skip..."

echo ""
echo "2. AIBS Peer Review Dataset"
echo "----------------------------"
echo "Downloading AIBS peer review data..."
echo "URL: https://www.aibs.org/spars/open-peer-review-data-sets.html"
echo "Note: This may require manual download. Please visit the URL above."
echo ""

echo ""
echo "3. Resume Corpus"
echo "----------------"
echo "Cloning Resume Corpus from GitHub..."
cd "$DATA_DIR"
if [ ! -d "resume_corpus" ]; then
    git clone https://github.com/florex/resume_corpus.git
    echo "Resume Corpus downloaded successfully!"
else
    echo "Resume Corpus already exists."
fi

echo ""
echo "4. Kaggle Datasets"
echo "------------------"
echo "For Kaggle datasets, please:"
echo "1. Install kaggle CLI: pip install kaggle"
echo "2. Setup API token: https://www.kaggle.com/docs/api"
echo "3. Download dataset:"
echo "   kaggle datasets download -d aminasalamt/ai-resume-screening-and-job-market-dataset-2026"
echo ""

echo "========================================"
echo "Dataset download guide complete!"
echo "========================================"
echo ""
echo "Note: If datasets are not available, the code will automatically"
echo "generate synthetic data for testing purposes."
