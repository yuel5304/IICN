#!/usr/bin/env bash
set -euo pipefail
for seed in 123 456 789; do
  for miss in 0.2 0.5 0.8; do
    python train.py --dataset fashionmnist --seed "$seed" --p-miss "$miss" \
      --eval-p-miss "$miss" --name "mcar_${miss}" --epochs 100
  done
done
