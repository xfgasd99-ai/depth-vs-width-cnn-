#!/usr/bin/env bash
# Run the CKA / gradient-flow / effective-dimensionality analyses for the
# Medium-budget models on CIFAR-100 (Figures 2-3 and Table 3 of the paper).
set -e
cd "$(dirname "$0")/.."

for config in C1 C2 C3 C4 C5; do
  python main.py analyze --dataset cifar100 --budget medium \
    --config "$config" --ckpt "runs/cifar100_medium_${config}_s0.pth"
done
echo "Analysis JSON written to results/."
