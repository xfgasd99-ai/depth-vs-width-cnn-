"""Effective dimensionality of learned representations.

Uses the participation ratio of the penultimate-layer feature
covariance: PR = (sum_i lambda_i)^2 / sum_i lambda_i^2, where lambda_i
are the covariance eigenvalues. PR is high when many directions carry
comparable variance and low when variance concentrates in few
directions. Reference: Maddox et al., 2020.
"""
import torch


def participation_ratio(features):
    """Participation ratio of a feature matrix (n_samples x dim)."""
    features = features.float()
    features = features - features.mean(dim=0, keepdim=True)
    n = features.size(0)
    cov = (features.t() @ features) / max(n - 1, 1)
    eigvals = torch.linalg.eigvalsh(cov)
    eigvals = torch.clamp(eigvals, min=0.0)
    s1 = eigvals.sum()
    s2 = (eigvals ** 2).sum()
    if s2 <= 0:
        return 0.0
    return (s1 * s1 / s2).item()


@torch.no_grad()
def effective_dimensionality(model, loader, device, max_samples=5000):
    """Participation ratio of penultimate features over `max_samples`."""
    model.to(device).eval()
    collected, seen = [], 0
    for images, _ in loader:
        images = images.to(device)
        _, _, pooled = model(images, return_features=True)
        collected.append(pooled.cpu())
        seen += images.size(0)
        if seen >= max_samples:
            break
    features = torch.cat(collected, dim=0)[:max_samples]
    return participation_ratio(features)
