# Depth vs. Width: Optimal Depth-to-Width Ratio in CNNs Under Fixed Parameter Budgets

Code for the empirical study of how the optimal depth-to-width ratio of
convolutional networks depends on task complexity, evaluated on
CIFAR-10, CIFAR-100 and Tiny-ImageNet under strictly controlled
parameter budgets.

## Overview

A single architectural family (`DWResNet`, four residual stages) is
used for every experiment. Depth `L` and base width `W` are varied
jointly so that the total parameter count stays fixed; five
configurations C1-C5 span the spectrum from very wide / shallow to
very deep / narrow.

| Config | Blocks/stage | Depth L | W (medium) | Params | rho = L/W |
|--------|--------------|---------|------------|--------|-----------|
| C1 (very wide)  | (1,1,1,1) |  8 | 58 | 4.07 M | 0.14 |
| C2 (wide)       | (1,2,2,1) | 12 | 50 | 3.93 M | 0.24 |
| C3 (balanced)   | (2,2,2,2) | 16 | 38 | 3.97 M | 0.42 |
| C4 (deep)       | (3,3,3,3) | 24 | 31 | 4.12 M | 0.77 |
| C5 (very deep)  | (4,5,5,4) | 36 | 25 | 3.87 M | 1.44 |

Three parameter budgets are supported: `small` (~1 M), `medium` (~4 M),
`large` (~10 M). Base widths for every budget are listed in
`src/config.py` and can be re-verified with `scripts/check_budget.py`.

## Repository layout

```
.
├── main.py                     # CLI entry point (train / analyze)
├── requirements.txt
├── src/
│   ├── config.py               # C1-C5 configs, budgets, base widths
│   ├── models.py               # DWResNet, BasicBlock, param counting
│   ├── data.py                 # CIFAR-10/100 & Tiny-ImageNet loaders
│   ├── train.py                # SGD+Nesterov, cosine LR, mixup
│   ├── utils.py                # seeding, metering, logging
│   └── analysis/
│       ├── cka.py              # linear CKA (representation similarity)
│       ├── gradient_flow.py    # per-layer gradient norms
│       └── effective_dim.py    # participation ratio
└── scripts/
    ├── check_budget.py         # verify / solve parameter budgets
    ├── run_main.sh             # full accuracy sweep (Table 2)
    └── run_analysis.sh         # CKA / gradient / eff-dim (Figs 2-3, Tab 3)
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

A CUDA-capable GPU is recommended. CIFAR-10/100 download automatically;
for Tiny-ImageNet, download `tiny-imagenet-200` into `./data/` and
regroup the validation images into per-class subfolders.

## Usage

Verify the parameter budgets reproduce the paper's Table 1:

```bash
python scripts/check_budget.py
```

Train a single configuration:

```bash
python main.py train --config C3 --budget medium --dataset cifar100 \
    --seed 0 --epochs 200
```

Run the representation / optimization analyses on a trained model:

```bash
python main.py analyze --config C3 --budget medium --dataset cifar100 \
    --ckpt runs/cifar100_medium_C3_s0.pth
```

Reproduce the full study (135 training runs + analysis):

```bash
bash scripts/run_main.sh        # main accuracy table
bash scripts/run_analysis.sh    # CKA / gradient flow / effective dim
```

Ablations are exposed as flags: `--no-residual` disables shortcuts,
`--norm group` switches to GroupNorm, `--strong-aug` enables
RandAugment and `--mixup 0.2` enables mixup.

## Reproducibility

Every run is seeded (`src/utils.set_seed`) and cuDNN is set to
deterministic mode. All paper numbers are means over seeds 0, 1, 2.
Training uses SGD with Nesterov momentum (0.9), weight decay 5e-4,
initial LR 0.1 with cosine annealing, batch size 128, and 200 epochs
on CIFAR / 120 epochs on Tiny-ImageNet.

## Results format

`main.py train` appends one JSON record per run to
`results/main.jsonl`; `main.py analyze` writes one
`results/analysis_<tag>.json` per model. Aggregate these to rebuild
the paper's tables and figures.

## License

Released under the MIT License (see `LICENSE`).
