import torch.nn as nn
from .fashionmnist import LeNet, Generator

class ConvDiscriminator(nn.Module):
    """Simple input-size-independent classifier for RGB images."""
    def __init__(self, channels, num_classes):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(channels, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.fc = nn.Linear(128, num_classes)
    def forward(self, x, return_feat=False):
        feat = self.features(x).flatten(1)
        logits = self.fc(feat)
        return (logits, feat) if return_feat else logits

MODEL_REGISTRY = {'conv': Generator}

def build_models(spec, args):
    if args.generator not in MODEL_REGISTRY:
        raise ValueError(f'Unknown generator: {args.generator}')
    gen = MODEL_REGISTRY[args.generator](in_channels=spec.channels * 2, out_channels=spec.channels)
    if args.discriminator == 'lenet':
        if spec.channels != 1 or spec.size != 28:
            raise ValueError('LeNet only supports 1x28x28 inputs; use --discriminator cnn for CIFAR10')
        disc = LeNet(in_ch=spec.channels, num_classes=spec.num_classes + 1)
    elif args.discriminator == 'cnn':
        disc = ConvDiscriminator(spec.channels, spec.num_classes + 1)
    else:
        raise ValueError(f'Unknown discriminator: {args.discriminator}')
    return gen, disc
