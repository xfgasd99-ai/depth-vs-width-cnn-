"""Entry point for the depth-vs-width study.

Examples
--------
Train one configuration:
    python main.py train --config C3 --budget medium --dataset cifar100 \
        --seed 0 --epochs 200

Run the representation / optimization analyses on a trained model:
    python main.py analyze --config C3 --budget medium --dataset cifar100 \
        --ckpt runs/cifar100_medium_C3_s0.pth
"""
import argparse
import json
import os

import torch

from src.config import get_config
from src.data import get_loaders
from src.models import build_model, count_parameters
from src.train import fit
from src.utils import JsonLogger, device_auto, set_seed
from src.analysis.cka import layerwise_cka_matrix
from src.analysis.gradient_flow import measure_gradient_flow
from src.analysis.effective_dim import effective_dimensionality


def _common_args(p):
    p.add_argument("--config", required=True, choices=["C1", "C2", "C3", "C4", "C5"])
    p.add_argument("--budget", default="medium", choices=["small", "medium", "large"])
    p.add_argument("--dataset", default="cifar100",
                   choices=["cifar10", "cifar100", "tiny-imagenet"])
    p.add_argument("--data-root", default="./data")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--norm", default="batch", choices=["batch", "group"])
    p.add_argument("--no-residual", action="store_true",
                   help="ablation: disable residual shortcuts")


def cmd_train(args):
    set_seed(args.seed)
    device = device_auto()
    cfg = get_config(args.config, args.budget, args.dataset,
                     norm_type=args.norm, use_residual=not args.no_residual)
    model = build_model(cfg)
    n_params = count_parameters(model)
    print(f"[{args.dataset}/{args.budget}/{args.config}] "
          f"L={cfg['depth']} W={cfg['base_width']} rho={cfg['ratio']:.3f} "
          f"params={n_params/1e6:.3f}M")

    epochs = args.epochs or (120 if args.dataset == "tiny-imagenet" else 200)
    train_loader, test_loader = get_loaders(
        args.dataset, args.data_root, args.batch_size, args.num_workers,
        strong_aug=args.strong_aug)
    result = fit(model, train_loader, test_loader, device, epochs=epochs,
                 lr=args.lr, mixup_alpha=args.mixup)

    os.makedirs("runs", exist_ok=True)
    tag = f"{args.dataset}_{args.budget}_{args.config}_s{args.seed}"
    torch.save({"state_dict": model.state_dict(), "config": cfg},
               f"runs/{tag}.pth")
    JsonLogger("results/main.jsonl").log({
        "tag": tag, "dataset": args.dataset, "budget": args.budget,
        "config": args.config, "seed": args.seed, "depth": cfg["depth"],
        "base_width": cfg["base_width"], "ratio": cfg["ratio"],
        "params": n_params, "best_test_acc": result["best_test_acc"]})
    print(f"best test acc: {result['best_test_acc']*100:.2f}%")


def cmd_analyze(args):
    set_seed(args.seed)
    device = device_auto()
    cfg = get_config(args.config, args.budget, args.dataset,
                     norm_type=args.norm, use_residual=not args.no_residual)
    model = build_model(cfg)
    if args.ckpt and os.path.exists(args.ckpt):
        model.load_state_dict(torch.load(args.ckpt, map_location=device)["state_dict"])
        print(f"loaded weights from {args.ckpt}")
    else:
        print("WARNING: no checkpoint; analyzing a randomly initialized model")
    model.to(device)

    train_loader, test_loader = get_loaders(
        args.dataset, args.data_root, args.batch_size, args.num_workers)

    cka = layerwise_cka_matrix(model, test_loader, device)
    grad = measure_gradient_flow(model, train_loader, device)
    eff_dim = effective_dimensionality(model, test_loader, device)

    os.makedirs("results", exist_ok=True)
    tag = f"{args.dataset}_{args.budget}_{args.config}_s{args.seed}"
    out = {"tag": tag, "cka_matrix": cka.tolist(),
           "gradient_flow": grad, "effective_dim": eff_dim}
    with open(f"results/analysis_{tag}.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"effective dimensionality: {eff_dim:.2f}")
    print(f"mean off-diagonal CKA: "
          f"{(cka.sum()-cka.diag().sum())/(cka.numel()-cka.size(0)):.3f}")
    print(f"saved -> results/analysis_{tag}.json")


def build_parser():
    parser = argparse.ArgumentParser(description="Depth-vs-Width CNN study")
    sub = parser.add_subparsers(dest="command", required=True)

    pt = sub.add_parser("train", help="train one configuration")
    _common_args(pt)
    pt.add_argument("--seed", type=int, default=0)
    pt.add_argument("--epochs", type=int, default=0,
                    help="0 = dataset default (200 / 120)")
    pt.add_argument("--lr", type=float, default=0.1)
    pt.add_argument("--mixup", type=float, default=0.0)
    pt.add_argument("--strong-aug", action="store_true",
                    help="ablation: enable RandAugment")
    pt.set_defaults(func=cmd_train)

    pa = sub.add_parser("analyze", help="run CKA / gradient / eff-dim analysis")
    _common_args(pa)
    pa.add_argument("--seed", type=int, default=0)
    pa.add_argument("--ckpt", default="", help="path to a trained checkpoint")
    pa.set_defaults(func=cmd_analyze)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
