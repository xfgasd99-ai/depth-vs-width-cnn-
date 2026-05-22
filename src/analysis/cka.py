"""Linear Centered Kernel Alignment (CKA).

CKA measures representational similarity between two feature matrices.
Reference: Kornblith et al., "Similarity of Neural Network
Representations Revisited", ICML 2019.
"""
import torch


def _center(gram):
    """Center a Gram matrix (HKH with the centering matrix H)."""
    n = gram.size(0)
    unit = torch.ones(n, n, device=gram.device, dtype=gram.dtype) / n
    identity = torch.eye(n, device=gram.device, dtype=gram.dtype)
    h = identity - unit
    return h @ gram @ h


def _hsic(gram_x, gram_y):
    """Hilbert-Schmidt Independence Criterion (biased estimator)."""
    return (_center(gram_x) * _center(gram_y)).sum()


def linear_cka(x, y):
    """Linear CKA between feature matrices x (n x p) and y (n x q).

    Each row is one example. Returns a scalar in [0, 1].
    """
    x = x.reshape(x.size(0), -1).float()
    y = y.reshape(y.size(0), -1).float()
    gram_x = x @ x.t()
    gram_y = y @ y.t()
    hsic_xy = _hsic(gram_x, gram_y)
    hsic_xx = _hsic(gram_x, gram_x)
    hsic_yy = _hsic(gram_y, gram_y)
    denom = (hsic_xx * hsic_yy).sqrt()
    if denom <= 0:
        return 0.0
    return (hsic_xy / denom).item()


@torch.no_grad()
def layerwise_cka_matrix(model, loader, device, max_samples=5000):
    """Compute the LxL within-network CKA matrix over `max_samples`.

    Features are global-average-pooled per layer so that layers of
    different spatial resolution remain comparable.
    """
    model.eval()
    pooled_per_layer = None
    seen = 0
    for images, _ in loader:
        images = images.to(device)
        _, feats, _ = model(images, return_features=True)
        gap = [f.mean(dim=(2, 3)) for f in feats]   # spatial average pool
        if pooled_per_layer is None:
            pooled_per_layer = [[] for _ in gap]
        for i, g in enumerate(gap):
            pooled_per_layer[i].append(g.cpu())
        seen += images.size(0)
        if seen >= max_samples:
            break

    layers = [torch.cat(chunks, dim=0)[:max_samples]
              for chunks in pooled_per_layer]
    num = len(layers)
    matrix = torch.zeros(num, num)
    for i in range(num):
        for j in range(i, num):
            value = linear_cka(layers[i], layers[j])
            matrix[i, j] = matrix[j, i] = value
    return matrix
