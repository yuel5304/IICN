from dataclasses import dataclass
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import datasets, transforms

@dataclass(frozen=True)
class DataSpec:
    channels: int
    size: int
    num_classes: int

class MaskedDataset(Dataset):
    """Fixed MCAR masks; tensors are in [-1, 1]. Returns (masked_x, mask, label, full_x).
    All samples have a mask; complete_fraction controls the fraction fully observed.
    """
    def __init__(self, base, complete_fraction, missing_rate, seed):
        if not 0 <= complete_fraction <= 1 or not 0 <= missing_rate <= 1:
            raise ValueError('complete_fraction and missing_rate must be in [0, 1]')
        self.base = base
        rng = torch.Generator().manual_seed(seed)
        sample, _ = base[0]
        self.masks = (torch.rand((len(base), *sample.shape), generator=rng) >= missing_rate).float()
        count = int(len(base) * complete_fraction)
        complete_ids = torch.randperm(len(base), generator=rng)[:count]
        self.masks[complete_ids] = 1.

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        x, y = self.base[index]
        mask = self.masks[index]
        return x * mask, mask, int(y), x

REGISTRY = {
    'fashionmnist': (datasets.FashionMNIST, DataSpec(1, 28, 10)),
    'mnist': (datasets.MNIST, DataSpec(1, 28, 10)),
    'cifar10': (datasets.CIFAR10, DataSpec(3, 32, 10)),
}

def make_loaders(args):
    if args.dataset not in REGISTRY:
        raise ValueError(f'Unknown dataset: {args.dataset}. Available: {list(REGISTRY)}')
    cls, spec = REGISTRY[args.dataset]
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,) * spec.channels, (0.5,) * spec.channels)])
    train_base = cls(root=args.data_dir, train=True, transform=transform, download=True)
    test_base = cls(root=args.data_dir, train=False, transform=transform, download=True)
    if not 0 < args.val_fraction < 1:
        raise ValueError('--val_fraction must be in (0,1)')
    n_val = max(1, int(len(train_base) * args.val_fraction))
    train_part, val_part = random_split(train_base, [len(train_base) - n_val, n_val], generator=torch.Generator().manual_seed(args.seed))
    train_ds = MaskedDataset(train_part, args.p_obs, args.p_miss, args.seed)
    # Validation/test always use fixed missing patterns, distinct from training.
    val_ds = MaskedDataset(val_part, args.eval_p_obs, args.eval_p_miss, args.seed + 1)
    test_ds = MaskedDataset(test_base, args.eval_p_obs, args.eval_p_miss, args.seed + 2)
    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=args.device.startswith('cuda'))
    return (DataLoader(train_ds, shuffle=True, **kw), DataLoader(val_ds, shuffle=False, **kw), DataLoader(test_ds, shuffle=False, **kw), spec)
