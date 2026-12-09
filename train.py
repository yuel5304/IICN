"""Uniform experiment entry point: python train.py --dataset ... --generator ..."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
from iicn.datasets import make_loaders, REGISTRY
from iicn.models import build_models
from iicn.trainer import IICNTrainer

def parse_args(argv=None):
    p = argparse.ArgumentParser(description='IICN standardized training')
    p.add_argument('--dataset', choices=sorted(REGISTRY), default='fashionmnist')
    p.add_argument('--generator', choices=['conv'], default='conv')
    p.add_argument('--discriminator', choices=['lenet','cnn'], default='lenet')
    p.add_argument('--data-dir', default='./data')
    p.add_argument('--output-dir', default='./runs')
    p.add_argument('--name', default='baseline')
    p.add_argument('--epochs', '--n_epochs', type=int, default=100)
    p.add_argument('--batch-size', '--batch_size', type=int, default=128)
    p.add_argument('--num-workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--p-obs', '--obs', type=float, default=0.5, help='complete training fraction')
    p.add_argument('--p-miss', '--random', type=float, default=0.5, help='missing pixel probability for incomplete training data')
    p.add_argument('--eval-p-obs', type=float, default=0., help='complete fraction for validation/test masks')
    p.add_argument('--eval-p-miss', type=float, default=0.5)
    p.add_argument('--val-fraction', type=float, default=0.2)
    p.add_argument('--glr', type=float, default=2e-4)
    p.add_argument('--dlr', type=float, default=2e-4)
    p.add_argument('--b1', type=float, default=0.9)
    p.add_argument('--b2', type=float, default=0.999)
    p.add_argument('--period', type=int, default=20)
    p.add_argument('--L1', type=int, default=10, help='number of semantic batches per period')
    p.add_argument('--beta', type=float, default=0., help='generator classification loss weight')
    p.add_argument('--feature-weight', '--alpha', type=float, default=0.)
    p.add_argument('--consistency-weight', type=float, default=0.1)
    p.add_argument('--recon-weight', type=float, default=0.)
    p.add_argument('--multiple', type=int, default=1, help='MC imputation samples at eval')
    p.add_argument('--snapshot-interval', type=int, default=5)
    p.add_argument('--max-snapshots', type=int, default=5)
    args = p.parse_args(argv)
    if args.epochs <= 0 or args.period <= 0 or not 0 <= args.L1 <= args.period or args.multiple <= 0:
        p.error('require epochs, period, multiple > 0 and 0 <= L1 <= period')
    if not all(0 <= x <= 1 for x in (args.p_obs,args.p_miss,args.eval_p_obs,args.eval_p_miss)):
        p.error('observation and missingness probabilities must be in [0,1]')
    if args.max_snapshots <= 0 or args.snapshot_interval <= 0:
        p.error('snapshot counts and interval must be positive')
    return args

def main():
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    run_dir = Path(args.output_dir) / args.dataset / args.name / f'seed_{args.seed}'
    if run_dir.exists() and any(run_dir.glob('metrics.jsonl')):
        raise FileExistsError(f'Existing experiment results: {run_dir} (change --name or --seed)')
    run_dir.mkdir(parents=True,exist_ok=True)
    with (run_dir/'config.json').open('w') as f: json.dump(vars(args), f, indent=2)
    train_loader,val_loader,test_loader,spec = make_loaders(args)
    g,d = build_models(spec,args)
    IICNTrainer(g,d,train_loader,val_loader,test_loader,spec,args,run_dir).fit()
if __name__ == '__main__': main()
