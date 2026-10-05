#!/bin/bash
# Batch runner for real LLM experiments
# This will take 12-24 hours to complete all experiments

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

OUTPUT_DIR="./artifacts"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

echo "=========================================="
echo "Starting Real LLM Experiments"
echo "Timestamp: $TIMESTAMP"
echo "Output: $OUTPUT_DIR"
echo "=========================================="
echo ""
echo "IMPORTANT: This will take 12-24 hours!"
echo "Estimated times per domain:"
echo "  - Education (50 tasks):  ~2-3 hours"
echo "  - Science (50 tasks):    ~2-3 hours"
echo "  - Talent (50 tasks):     ~2-3 hours"
echo ""
echo "Starting in 5 seconds... (Ctrl+C to cancel)"
sleep 5

# Education Domain
echo ""
echo "=========================================="
echo "1/3: Education Domain (50 tasks)"
echo "Started: $(date)"
echo "=========================================="
python3 experiments/run_education.py --num_tasks 50 --use_real_llm \
    2>&1 | tee "$OUTPUT_DIR/real_llm_education_50_${TIMESTAMP}.log"
echo "Completed: $(date)"

# Science Domain
echo ""
echo "=========================================="
echo "2/3: Science Domain (50 tasks)"
echo "Started: $(date)"
echo "=========================================="
python3 experiments/run_science.py --num_tasks 50 \
    2>&1 | tee "$OUTPUT_DIR/real_llm_science_50_${TIMESTAMP}.log"
echo "Completed: $(date)"

# Talent Domain
echo ""
echo "=========================================="
echo "3/3: Talent Domain (50 tasks)"
echo "Started: $(date)"
echo "=========================================="
python3 experiments/run_talent.py --num_tasks 50 \
    2>&1 | tee "$OUTPUT_DIR/real_llm_talent_50_${TIMESTAMP}.log"
echo "Completed: $(date)"

echo ""
echo "=========================================="
echo "All Experiments Complete!"
echo "Finished: $(date)"
echo "=========================================="
echo ""
echo "Results saved to:"
echo "  - $OUTPUT_DIR/education_exp_results.json"
echo "  - $OUTPUT_DIR/science_exp_results.json"
echo "  - $OUTPUT_DIR/talent_exp_results.json"
echo ""
echo "Logs saved to:"
echo "  - $OUTPUT_DIR/real_llm_*_${TIMESTAMP}.log"
