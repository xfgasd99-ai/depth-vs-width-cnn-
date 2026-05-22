"""Training and evaluation loop for a single configuration."""
import torch
import torch.nn as nn
from tqdm import tqdm

from .utils import AverageMeter, accuracy


def make_optimizer(model, lr=0.1, momentum=0.9, weight_decay=5e-4):
    """SGD with Nesterov momentum, as used throughout the paper."""
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum,
                           weight_decay=weight_decay, nesterov=True)


def make_scheduler(optimizer, epochs):
    """Cosine-annealed learning rate over the full training run."""
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)


def train_one_epoch(model, loader, optimizer, criterion, device,
                    mixup_alpha=0.0):
    """Run a single training epoch; return (loss, accuracy)."""
    model.train()
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)

        if mixup_alpha > 0.0:
            lam = torch.distributions.Beta(mixup_alpha, mixup_alpha).sample()
            lam = float(lam)
            perm = torch.randperm(images.size(0), device=device)
            images = lam * images + (1.0 - lam) * images[perm]
            logits = model(images)
            loss = (lam * criterion(logits, targets)
                    + (1.0 - lam) * criterion(logits, targets[perm]))
        else:
            logits = model(images)
            loss = criterion(logits, targets)

        loss.backward()
        optimizer.step()

        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(accuracy(logits, targets), images.size(0))
    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate on a loader; return (loss, accuracy)."""
    model.eval()
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)
        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(accuracy(logits, targets), images.size(0))
    return loss_meter.avg, acc_meter.avg


def fit(model, train_loader, test_loader, device, epochs=200,
        lr=0.1, mixup_alpha=0.0, verbose=True):
    """Full training run. Returns a dict with the best test accuracy."""
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, lr=lr)
    scheduler = make_scheduler(optimizer, epochs)

    best_acc, history = 0.0, []
    epoch_iter = tqdm(range(epochs), disable=not verbose)
    for epoch in epoch_iter:
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer,
                                          criterion, device, mixup_alpha)
        te_loss, te_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()
        best_acc = max(best_acc, te_acc)
        history.append({"epoch": epoch, "train_loss": tr_loss,
                        "train_acc": tr_acc, "test_loss": te_loss,
                        "test_acc": te_acc})
        if verbose:
            epoch_iter.set_description(
                f"ep{epoch} tr {tr_acc:.3f} te {te_acc:.3f} best {best_acc:.3f}")
    return {"best_test_acc": best_acc,
            "final_test_acc": history[-1]["test_acc"],
            "history": history}
