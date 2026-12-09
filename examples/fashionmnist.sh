#!/usr/bin/env bash
set -euo pipefail
python train.py --dataset fashionmnist --generator unet --discriminator lenet \
  --p-obs 0.5 --p-miss 0.5 --eval-p-obs 0 --eval-p-miss 0.5 \
  --epochs 100 --period 20 --L1 10 --multiple 10 --seed 123 --name main
