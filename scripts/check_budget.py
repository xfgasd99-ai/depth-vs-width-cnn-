"""Verify / solve parameter budgets for the C1-C5 configurations.

Run from the repository root:
    python scripts/check_budget.py

Prints, for each (budget, config), the base width, exact parameter
count and depth-to-width ratio. Use this to re-tune `BASE_WIDTH` in
src/config.py if the architecture is modified.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import BLOCKS_PER_STAGE, BASE_WIDTH, BUDGET_TARGET, depth_of
from src.models import DWResNet, count_parameters


def param_count(blocks, width, num_classes=100):
    model = DWResNet(num_classes=num_classes, blocks_per_stage=blocks,
                     base_width=width)
    return count_parameters(model)


def solve_width(blocks, target, num_classes=100, lo=8, hi=512):
    """Binary-search the base width that hits `target` parameters."""
    for _ in range(40):
        mid = (lo + hi) // 2
        if param_count(blocks, mid, num_classes) < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def main():
    for budget, target in BUDGET_TARGET.items():
        print(f"\n=== {budget} budget (target ~{target/1e6:.1f}M) ===")
        for cfg in ("C1", "C2", "C3", "C4", "C5"):
            blocks = BLOCKS_PER_STAGE[cfg]
            width = BASE_WIDTH[budget][cfg]
            params = param_count(blocks, width)
            depth = depth_of(cfg)
            solved = solve_width(blocks, target)
            print(f"  {cfg}: blocks={blocks} L={depth:2d} W={width:3d} "
                  f"params={params/1e6:6.3f}M rho={depth/width:5.3f} "
                  f"(exact-budget width would be {solved})")


if __name__ == "__main__":
    main()
