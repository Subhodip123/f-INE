#!/usr/bin/env python3
import argparse
import os
import sys
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import torch


def load_series(root_dir: str, key: str) -> List[float]:
    path = os.path.join(root_dir, key)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")
    data = torch.load(path)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict in {path}, got {type(data)}")
    return data


def plot_hist(
    O: List[float], Op: List[float], out_path: str, title: str, bins: int, dpi: int
):
    O = np.asarray(O, dtype=float)
    Op = np.asarray(Op, dtype=float)

    plt.figure(figsize=(8, 5))
    # Choose a common range to make overlays comparable
    vmin = float(min(O.min(), Op.min()))
    vmax = float(max(O.max(), Op.max()))
    if vmin == vmax:
        vmin -= 1e-6
        vmax += 1e-6

    plt.hist(
        O,
        bins=bins,
        range=(vmin, vmax),
        alpha=0.5,
        color="#1f77b4",
        label="O",
        density=True,
    )
    plt.hist(
        Op,
        bins=bins,
        range=(vmin, vmax),
        alpha=0.5,
        color="#ff7f0e",
        label="O'",
        density=True,
    )

    mO = float(np.mean(O))
    mOp = float(np.mean(Op))
    plt.axvline(
        mO, color="#1f77b4", linestyle="--", linewidth=1.5, label=f"mean O = {mO:.4f}"
    )
    plt.axvline(
        mOp,
        color="#ff7f0e",
        linestyle="--",
        linewidth=1.5,
        label=f"mean O' = {mOp:.4f}",
    )

    plt.title(title)
    plt.xlabel("Value")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()


def main():
    ap = argparse.ArgumentParser("Plot histograms of O and O' for given ids")
    ap.add_argument(
        "--fine_dir",
        required=True,
        help="Directory with O_by_id.pt and Oprime_by_id.pt",
    )
    ap.add_argument("--ids", nargs="+", required=True, help="List of ids to plot")
    ap.add_argument("--bins", type=int, default=30)
    ap.add_argument("--dpi", type=int, default=120)
    ap.add_argument(
        "--out_dir", default=None, help="Output directory (defaults to fine_dir)"
    )
    args = ap.parse_args()

    out_dir = args.out_dir or args.fine_dir
    os.makedirs(out_dir, exist_ok=True)

    try:
        O_by_id = load_series(args.fine_dir, "O_by_id.pt")
        Op_by_id = load_series(args.fine_dir, "Oprime_by_id.pt")
    except Exception as e:
        print(f"Error loading O/O' dicts: {e}", file=sys.stderr)
        sys.exit(1)

    for iid in args.ids:
        key = str(iid)
        if key not in O_by_id or key not in Op_by_id:
            print(f"Warning: id {key} missing in O or O' dicts; skipping")
            continue
        O = O_by_id[key]
        Op = Op_by_id[key]
        if not isinstance(O, (list, tuple)) or not isinstance(Op, (list, tuple)):
            print(f"Warning: id {key} has invalid series; skipping")
            continue
        out_path = os.path.join(out_dir, f"hist_{key}.png")
        title = f"Histograms for id={key} (T={len(O)})"
        plot_hist(O, Op, out_path, title, bins=args.bins, dpi=args.dpi)
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
