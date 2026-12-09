# IICN — Standardized Training Framework

Research-oriented experiment code for **Imputation-Incorporated Classification Networks (IICN)** on images with missing features. One CLI, reusable training loop, dataset registry, model registry, seed-controlled splits, and standardized metrics/checkpoints.

> **Scope:** This release supports FashionMNIST, and CIFAR-10 as image datasets. 

## Structure

```text
train.py                    # Single CLI for all experiments
iicn/datasets/__init__.py   # Dataset registry, MCAR masks, train/val/test split
iicn/models/__init__.py     # Model registry; LeNet / CNN / Conv generator
iicn/models/      # FashionMNIST models
iicn/trainer.py            # Shared IICN optimization and evaluation
examples/                  # Single experiment + multi-seed sweep
tests/                     # Interface-level checks
```
k
## Installk

Use a compatible [PyTorch](https://pytorch.org/get-started/locally/) and torchvision installation, then:

```bash
pip install -r requirements.txt
python train.py --help
```

## Run

```bash
python train.py --dataset fashionmnist --generator unet --discriminator lenet \
  --p-obs 0.5 --p-miss 0.5 --eval-p-obs 0 --eval-p-miss 0.5 \
  --period 20 --L1 10 --epochs 100 --multiple 10 --seed 123 --name baseline
```

To use CIFAR-10, select an RGB-compatible discriminator:

```bash
python train.py --dataset cifar10 --generator conv --discriminator cnn --epochs 100
```

Multi-run grid:

```bash
bash examples/sweep.sh
```

## Arguments

| Group | Flags | Meaning |
|---|---|---|
| Dataset | `--dataset`, `--data-dir` | Dataset and download path |
| Missingness | `--p-obs`, `--p-miss` | Fraction of fully complete training samples, pixel missing probability on others |
| Evaluation | `--eval-p-obs`, `--eval-p-miss`, `--multiple` | Fixed validation/test masks, MC draws |
| Architecture | `--generator`, `--discriminator` | Registerable model selection |
| Optimization | `--glr`, `--dlr`, `--period`, `--L1`, `--beta` | Learning rates and alternating schedule |
| Losses | `--feature-weight`, `--consistency-weight`, `--recon-weight` | Optional generator regularizers |
| Reproduction | `--seed`, `--val-fraction`, `--name` | Seed, holdout split, run ID |

## Output

Each run writes `runs/<dataset>/<name>/seed_<seed>/` with `config.json`, `metrics.jsonl`, `best.pt` and `test_metrics.json`. Best model is selected **using validation incomplete accuracy**; the held-out test set is evaluated once after training.

Metrics include both `acc_full` / `nll_full` on paired original complete inputs and `acc_inc` / `nll_inc` on incomplete inputs. Full and incomplete probabilities are normalized over the real classes (excluding the fake class).

## Extension interfaces

- Dataset: register a torchvision-style dataset in `iicn/datasets/__init__.py` and set `DataSpec(channels, size, num_classes)`; a loader emits `(masked_x, mask, label, full_x)`.
- Model: register a generator accepting concatenated `(noisy_x, mask)` with output shaped like `x`, and a discriminator returning `C+1` logits and supporting `return_feat=True`.
- Method: the optimizer and evaluation live only in `iicn/trainer.py`; implementations of further learning methods can be added without duplicating dataset handling.

## Important reproducibility notes

The original script contains extra research branches and several ad-hoc details. The new trainer implements the main alternating real/fake vs semantic discriminator optimization, generator adversarial training, and optional losses, but **is not numerically or behaviorally identical to the legacy script**. In particular, the historic code's snapshot logic and auxiliary losses have been normalized, and the new mask generation uses fixed seeded masks with randomized complete-example assignment. Re-run all reported experiments before claiming reproduction. The original script remains available as `legacy_train_fashionmnist.py`.
