"""Per-layer gradient-norm measurement (trainability probe).

Averages the L2 norm of the gradient of each convolutional layer over
the first `num_batches` minibatches of training, before the weights
have moved far from initialization. Produces the curves in the
"Gradient Flow and Trainability" section of the paper.
"""
import torch
import torch.nn as nn


def measure_gradient_flow(model, loader, device, num_batches=200):
    """Return a list of (relative_depth, mean_log10_grad_norm) tuples.

    `relative_depth` is l / L, the position of the conv layer in the
    network normalized to [0, 1].
    """
    model.to(device).train()
    criterion = nn.CrossEntropyLoss()

    conv_layers = [(name, m) for name, m in model.named_modules()
                   if isinstance(m, nn.Conv2d)]
    num_layers = len(conv_layers)
    accum = {name: 0.0 for name, _ in conv_layers}
    counted = 0

    for batch_idx, (images, targets) in enumerate(loader):
        if batch_idx >= num_batches:
            break
        images, targets = images.to(device), targets.to(device)
        model.zero_grad(set_to_none=True)
        loss = criterion(model(images), targets)
        loss.backward()
        for name, module in conv_layers:
            if module.weight.grad is not None:
                accum[name] += module.weight.grad.detach().norm(2).item()
        counted += 1

    counted = max(counted, 1)
    curve = []
    for idx, (name, _) in enumerate(conv_layers):
        mean_norm = accum[name] / counted
        rel_depth = (idx + 0.5) / num_layers
        log_norm = torch.log10(torch.tensor(max(mean_norm, 1e-12))).item()
        curve.append((rel_depth, log_norm))
    return curve
