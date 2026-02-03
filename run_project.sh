#!/bin/bash
# AI Topology ML Project Execution Script

echo "========================================="
echo "AI TOPOLOGY ML PROJECT"
echo "Environment: qubittopoai"
echo "Project Root: $(pwd)"
echo "========================================="

# Check environment
if [[ "$CONDA_DEFAULT_ENV" != "qubittopoai" ]]; then
    echo "ERROR: Not in qubittopoai environment!"
    echo "Run: conda activate qubittopoai"
    exit 1
fi

# Check GPU
echo "Checking GPU availability..."
nvidia-smi --query-gpu=name,memory.total --format=csv

echo ""
echo "Available phases:"
echo "1. Data Curation"
echo "2. Model Development"
echo "3. Training & Validation"
echo "4. Integration Testing"
echo "5. Paper Preparation"
echo ""
echo "Navigate to phase directories and follow documentation."
