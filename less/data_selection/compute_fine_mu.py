import argparse
import os
import json
from typing import Dict, List

import numpy as np
import torch


def norm_ppf(p: float) -> float:
    t = torch.as_tensor(p, dtype=torch.float64)
    return float(
        torch.sqrt(torch.tensor(2.0, dtype=torch.float64)) * torch.erfinv(2.0 * t - 1.0)
    )


def compute_mu_for_instance(
    O: np.ndarray,
    Oprime: np.ndarray,
    num_partition: int = 100,
    metric: str = "grad",
) -> float:
    assert O.ndim == 1 and Oprime.ndim == 1 and O.shape == Oprime.shape

    # Directly use O and O' distributions as provided
    O_tilde = O
    Oprime_tilde = Oprime

    mO = O_tilde.mean()
    mOp = Oprime_tilde.mean()

    min_thr = float(min(O_tilde.min(), Oprime_tilde.min()))
    max_thr = float(max(O_tilde.max(), Oprime_tilde.max()))
    if not (min_thr <= max_thr):
        return 0.0

    eps = 1e-4
    if max_thr - min_thr < 2 * eps:
        return 0.0

    mus: List[float] = []
    # Branch follows the provided code's sign logic

    # positive influence (loss), negative (grad)
    for thr in np.linspace(min_thr + eps, max_thr - eps, num_partition):
        # alpha: fraction of O_tilde >= thr
        O_pred_O = int(np.sum(O_tilde < thr))
        O_pred_O_prime = int(np.sum(O_tilde >= thr))
        denom = O_pred_O_prime + O_pred_O
        if denom == 0:
            continue
        alpha = O_pred_O_prime / denom

        # beta: fraction of Oprime_tilde < thr
        O_prime_pred_O_prime = int(np.sum(Oprime_tilde >= thr))
        O_prime_pred_O = int(np.sum(Oprime_tilde < thr))
        denom_b = O_prime_pred_O + O_prime_pred_O_prime
        if denom_b == 0:
            continue
        beta = O_prime_pred_O / denom_b

        alpha = float(np.clip(alpha, 1e-5, 1 - 1e-5))
        beta = float(np.clip(beta, 1e-5, 1 - 1e-5))
        mu = norm_ppf(1 - alpha) - norm_ppf(beta)
        mus.append(mu)
    est = max(mus) if mus else 0.0
    if metric == "loss":
        est = -est


    return float(est)


def main():
    ap = argparse.ArgumentParser("Compute FINE mu per instance from O and O' dicts")
    ap.add_argument("--O_by_id", required=True, help="Path to O_by_id.pt (dict)")
    ap.add_argument(
        "--Oprime_by_id", required=True, help="Path to Oprime_by_id.pt (dict)"
    )
    ap.add_argument("--output_path", required=True, help="Root to save outputs")
    ap.add_argument("--train_name", required=True)
    ap.add_argument("--eval_name", required=True)
    ap.add_argument("--num_partition", type=int, default=100)
    ap.add_argument("--metric", choices=["grad", "loss"], default="grad")
    args = ap.parse_args()

    os.makedirs(args.output_path, exist_ok=True)

    O_by_id: Dict[str, List[float]] = torch.load(args.O_by_id)
    Oprime_by_id: Dict[str, List[float]] = torch.load(args.Oprime_by_id)

    # Align ids intersection
    ids = sorted(set(O_by_id.keys()) & set(Oprime_by_id.keys()))
    mu_by_id: Dict[str, float] = {}

    for iid in ids:
        O = np.asarray(O_by_id[iid], dtype=np.float64)
        Op = np.asarray(Oprime_by_id[iid], dtype=np.float64)
        if O.shape != Op.shape or O.ndim != 1:
            continue
        mu = compute_mu_for_instance(
            O, Op, num_partition=args.num_partition, metric=args.metric
        )
        mu_by_id[iid] = mu

    # Save raw mu mapping
    out_mu = os.path.join(args.output_path, "mu_by_id.pt")
    torch.save(mu_by_id, out_mu)

    # Also save as JSONL (sorted desc by mu)
    jsonl_path = os.path.join(args.output_path, "mu_by_id.jsonl")
    items = sorted(
        ((k, float(v)) for k, v in mu_by_id.items()), key=lambda x: x[1], reverse=True
    )
    with open(jsonl_path, "w") as f:
        for k, v in items:
            f.write(json.dumps({"id": str(k), "mu": v}) + "\n")

    # Also write to selection-compatible location
    sel_dir = os.path.join(args.output_path, args.eval_name)
    os.makedirs(sel_dir, exist_ok=True)
    sel_file = os.path.join(sel_dir, f"{args.train_name}_influence_mapping_by_id.pt")
    torch.save(mu_by_id, sel_file)


if __name__ == "__main__":
    main()
