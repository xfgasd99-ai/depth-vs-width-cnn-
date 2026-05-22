"""Experiment configurations for the depth-vs-width study.

The five configurations C1-C5 span the depth-to-width spectrum under a
fixed parameter budget. Depth L (number of conv layers inside residual
blocks) = 2 * sum(blocks_per_stage) and is held fixed across budgets;
the base width is re-solved per budget so that the total parameter
count matches the target. The widths below were obtained with
`scripts/check_budget.py` and reproduce Table 1 of the paper.
"""

# Block distribution across the four residual stages for each config.
BLOCKS_PER_STAGE = {
    "C1": (1, 1, 1, 1),   # L = 8   (very wide)
    "C2": (1, 2, 2, 1),   # L = 12  (wide)
    "C3": (2, 2, 2, 2),   # L = 16  (balanced)
    "C4": (3, 3, 3, 3),   # L = 24  (deep)
    "C5": (4, 5, 5, 4),   # L = 36  (very deep)
}

# Base width W per (budget, config). Solved to match the target budget
# (integer-rounded). Stage widths are W, 2W, 4W, 8W.
BASE_WIDTH = {
    "small":  {"C1": 29, "C2": 25, "C3": 19, "C4": 15, "C5": 13},   # ~1.0 M
    "medium": {"C1": 58, "C2": 50, "C3": 38, "C4": 31, "C5": 25},   # ~4.0 M
    "large":  {"C1": 91, "C2": 80, "C3": 60, "C4": 48, "C5": 40},   # ~10.0 M
}

BUDGET_TARGET = {"small": 1.0e6, "medium": 4.0e6, "large": 10.0e6}

DATASET_CLASSES = {"cifar10": 10, "cifar100": 100, "tiny-imagenet": 200}
DATASET_INPUT_SIZE = {"cifar10": 32, "cifar100": 32, "tiny-imagenet": 64}


def depth_of(config):
    """Return depth L = 2 * total blocks for a config name."""
    return 2 * sum(BLOCKS_PER_STAGE[config])


def get_config(config, budget, dataset, norm_type="batch",
               use_residual=True, num_groups=16):
    """Assemble a full config dict consumed by `build_model`."""
    if config not in BLOCKS_PER_STAGE:
        raise ValueError(f"unknown config '{config}', expected C1..C5")
    if budget not in BASE_WIDTH:
        raise ValueError(f"unknown budget '{budget}'")
    if dataset not in DATASET_CLASSES:
        raise ValueError(f"unknown dataset '{dataset}'")
    width = BASE_WIDTH[budget][config]
    return {
        "config": config,
        "budget": budget,
        "dataset": dataset,
        "blocks_per_stage": BLOCKS_PER_STAGE[config],
        "base_width": width,
        "depth": depth_of(config),
        "ratio": depth_of(config) / width,          # rho = L / W
        "num_classes": DATASET_CLASSES[dataset],
        "input_size": DATASET_INPUT_SIZE[dataset],
        "norm_type": norm_type,
        "use_residual": use_residual,
        "num_groups": num_groups,
    }
