"""Small training/eval helpers: seeding, metering, logging."""
import json
import os
import random
import time

import numpy as np
import torch


def set_seed(seed):
    """Seed Python, NumPy and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Deterministic cuDNN; slightly slower but reproducible.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class AverageMeter:
    """Tracks a running average of a scalar quantity."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, value, n=1):
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self):
        return self.sum / max(self.count, 1)


@torch.no_grad()
def accuracy(logits, targets):
    """Top-1 accuracy (fraction in [0, 1])."""
    pred = logits.argmax(dim=1)
    return (pred == targets).float().mean().item()


class JsonLogger:
    """Appends one JSON record per line to a results file."""

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def log(self, record):
        record = dict(record, timestamp=time.time())
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")
        return record


def device_auto():
    """Pick CUDA if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
