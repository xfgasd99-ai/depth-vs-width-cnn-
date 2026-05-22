"""Dataset loaders for CIFAR-10, CIFAR-100 and Tiny-ImageNet.

CIFAR-10/100 are downloaded automatically by torchvision. Tiny-ImageNet
must be downloaded manually and arranged as an ImageFolder:

    <root>/tiny-imagenet-200/train/<wnid>/images/*.JPEG
    <root>/tiny-imagenet-200/val/  (run scripts/prepare_tiny_imagenet.py
                                    once to regroup val images by class)
"""
import os
import torch
from torchvision import datasets, transforms

# Per-dataset channel statistics.
_STATS = {
    "cifar10":       ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100":      ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    "tiny-imagenet": ((0.4802, 0.4481, 0.3975), (0.2770, 0.2691, 0.2821)),
}


def _train_transform(dataset, strong_aug=False):
    mean, std = _STATS[dataset]
    size = 64 if dataset == "tiny-imagenet" else 32
    ops = [transforms.RandomCrop(size, padding=size // 8),
           transforms.RandomHorizontalFlip()]
    if strong_aug:
        # RandAugment is used only for the augmentation ablation.
        ops.append(transforms.RandAugment(num_ops=2, magnitude=9))
    ops += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(ops)


def _test_transform(dataset):
    mean, std = _STATS[dataset]
    return transforms.Compose([transforms.ToTensor(),
                               transforms.Normalize(mean, std)])


def get_loaders(dataset, data_root="./data", batch_size=128,
                num_workers=4, strong_aug=False):
    """Return (train_loader, test_loader) for the requested dataset."""
    train_tf = _train_transform(dataset, strong_aug)
    test_tf = _test_transform(dataset)

    if dataset == "cifar10":
        train = datasets.CIFAR10(data_root, train=True, download=True,
                                 transform=train_tf)
        test = datasets.CIFAR10(data_root, train=False, download=True,
                                transform=test_tf)
    elif dataset == "cifar100":
        train = datasets.CIFAR100(data_root, train=True, download=True,
                                  transform=train_tf)
        test = datasets.CIFAR100(data_root, train=False, download=True,
                                 transform=test_tf)
    elif dataset == "tiny-imagenet":
        base = os.path.join(data_root, "tiny-imagenet-200")
        train = datasets.ImageFolder(os.path.join(base, "train"),
                                     transform=train_tf)
        test = datasets.ImageFolder(os.path.join(base, "val"),
                                    transform=test_tf)
    else:
        raise ValueError(f"unknown dataset '{dataset}'")

    train_loader = torch.utils.data.DataLoader(
        train, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True)
    test_loader = torch.utils.data.DataLoader(
        test, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader
