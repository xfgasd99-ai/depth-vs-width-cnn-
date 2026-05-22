#!/usr/bin/env bash
# Reproduce the main accuracy table (Table 2 of the paper).
# Trains all 5 configurations x 3 datasets x 3 budgets x 3 seeds.
# WARNING: this is the full sweep (135 runs); use a GPU cluster.
set -e
cd "$(dirname "$0")/.."

for dataset in cifar10 cifar100 tiny-imagenet; do
  for budget in small medium large; do
    for config in C1 C2 C3 C4 C5; do
      for seed in 0 1 2; do
        echo ">>> $dataset / $budget / $config / seed $seed"
        python main.py train --dataset "$dataset" --budget "$budget" \
          --config "$config" --seed "$seed"
      done
    done
  done
done
echo "All runs finished. Aggregate results/main.jsonl for the final table."
