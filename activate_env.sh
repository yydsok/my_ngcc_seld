#!/bin/bash
# Script to activate the ngcc-seld conda environment

echo "Activating ngcc-seld conda environment..."
source /home/yjp/miniconda3/etc/profile.d/conda.sh
conda activate ngcc-seld

echo "Environment activated successfully!"
echo ""
echo "Python version: $(python --version)"
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo ""
echo "To run the training script, use:"
echo "  python train_seldnet.py"
echo ""
echo "To deactivate the environment, use:"
echo "  conda deactivate"