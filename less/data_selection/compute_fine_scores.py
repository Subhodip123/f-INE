import argparse
import os
from typing import List, Tuple, Dict, Optional

import torch
from torch.nn.functional import normalize
from tqdm import tqdm


def list_checkpoints(model_root: str) -> List[str]:
    paths = []
    for name in sorted(os.listdir(model_root)):
        if name.startswith("checkpoint-") and os.path.isdir(
            os.path.join(model_root, name)
        ):
            paths.append(os.path.join(model_root, name))
    return paths


def load_chunked_grads(dir_path: str) -> torch.Tensor:
    files = [
        f for f in os.listdir(dir_path) if f.startswith("grads-") and f.endswith(".pt")
    ]
    if not files:
        raise FileNotFoundError(f"No grads-*.pt found under {dir_path}")
    files.sort(key=lambda x: int(x.split(".")[0].split("-")[1]))
    parts = []
    for f in files:
        x = torch.load(os.path.join(dir_path, f))
        parts.append(x)
    X = torch.cat(parts, dim=0)
    return normalize(X, dim=1)


def iter_train_chunks(
    dir_path: str,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List]]:
    """Yield (chunk_tensor, indices_chunk, ids_chunk_or_None) for training grads.
    All tensors normalized row-wise.
    """
    files = [
        f for f in os.listdir(dir_path) if f.startswith("grads-") and f.endswith(".pt")
    ]
    files.sort(key=lambda x: int(x.split(".")[0].split("-")[1]))
    for f in files:
        idx_name = f.replace("grads-", "indices-")
        ids_name = f.replace("grads-", "ids-")
        X = torch.load(os.path.join(dir_path, f))
        X = normalize(X, dim=1)
        idx: Optional[torch.Tensor] = None
        ids: Optional[List] = None
        idx_path = os.path.join(dir_path, idx_name)
        if os.path.exists(idx_path):
            idx = torch.load(idx_path)
        ids_path = os.path.join(dir_path, ids_name)
        if os.path.exists(ids_path):
            ids = torch.load(ids_path)
        yield X, idx, ids


def gather_all_ids(train_dir: str) -> List[str]:
    """Gather full ordered id list for the training set from one checkpoint dir.
    Falls back to positional indices as strings when ids are missing.
    """
    files = [
        f for f in os.listdir(train_dir) if f.startswith("grads-") and f.endswith(".pt")
    ]
    files.sort(key=lambda x: int(x.split(".")[0].split("-")[1]))
    all_ids: List[str] = []
    for f in files:
        ids_name = f.replace("grads-", "ids-")
        idx_name = f.replace("grads-", "indices-")
        ids_path = os.path.join(train_dir, ids_name)
        if os.path.exists(ids_path):
            chunk_ids = torch.load(ids_path)
            if isinstance(chunk_ids, torch.Tensor):
                chunk_ids = chunk_ids.tolist()
            all_ids.extend([str(x) for x in chunk_ids])
        else:
            idx_path = os.path.join(train_dir, idx_name)
            if os.path.exists(idx_path):
                idx = torch.load(idx_path)
                if isinstance(idx, torch.Tensor):
                    idx = idx.tolist()
                all_ids.extend([str(int(x)) for x in idx])
            else:
                X = torch.load(os.path.join(train_dir, f))
                n = X.shape[0]
                start = len(all_ids)
                all_ids.extend([str(i) for i in range(start, start + n)])
    return all_ids


def main():
    p = argparse.ArgumentParser("Compute FINE O and O' per checkpoint per instance")
    p.add_argument("--model_root", required=True, help="Path with checkpoint-* subdirs")
    p.add_argument(
        "--grads_root", required=True, help="Root for LESS grads (train/eval)"
    )
    p.add_argument("--fine_root", required=True, help="Root for FINE batch grads")
    p.add_argument("--train_name", required=True)
    p.add_argument("--eval_name", required=True)
    p.add_argument("--dim", default="8192")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--output_path", required=True)
    args = p.parse_args()

    os.makedirs(args.output_path, exist_ok=True)

    ckpt_dirs = list_checkpoints(args.model_root)
    if not ckpt_dirs:
        raise FileNotFoundError(f"No checkpoint-* directories under {args.model_root}")

    # Build full id list from the first available checkpoint's train dir
    first_ckpt_num = os.path.basename(ckpt_dirs[0]).split("-")[-1]
    first_train_dir = os.path.join(
        args.grads_root,
        f"{args.train_name}-ckpt{first_ckpt_num}-sgd",
        f"dim{args.dim}",
        f"dim{args.dim}",
    )
    all_ids = gather_all_ids(first_train_dir)
    id_to_O: Dict[str, List[float]] = {i: [] for i in all_ids}
    id_to_Oprime: Dict[str, List[float]] = {i: [] for i in all_ids}

    for ckpt_path in ckpt_dirs:
        ckpt_name = os.path.basename(ckpt_path)
        ckpt_num = ckpt_name.split("-")[-1]

        # Paths (handle double dim directory by including dim twice if that is how it's stored)
        train_dir = os.path.join(
            args.grads_root,
            f"{args.train_name}-ckpt{ckpt_num}-sgd",
            f"dim{args.dim}",
            f"dim{args.dim}",
        )
        eval_dir = os.path.join(
            args.grads_root,
            f"{args.eval_name}-ckpt{ckpt_num}-sgd",
            f"dim{args.dim}",
            f"dim{args.dim}",
        )
        fine_dir = os.path.join(
            args.fine_root, f"{args.train_name}-ckpt{ckpt_num}-sgd", f"dim{args.dim}"
        )

        if not os.path.exists(fine_dir):
            raise FileNotFoundError(f"FINE dir missing: {fine_dir}")

        # Load eval grads (normalize)
        V = load_chunked_grads(eval_dir)  # (M, D)

        # Load batch A/B (normalize)
        A = torch.load(os.path.join(fine_dir, "batchA-grad.pt"))
        B = torch.load(os.path.join(fine_dir, "batchB-grad.pt"))
        A = normalize(A, dim=1)
        B = normalize(B, dim=1)

        # Scalars O_base and O'_const for this ckpt (mean over test)
        o_b = (V @ A.T).mean().item() / float(args.batch_size)
        o_p = (V @ B.T).mean().item() / float(args.batch_size + 1)

        # Per-instance increments inc_t = mean_over_test(T @ V^T)/(B+1)
        # Stream over train chunks so we don't load all into RAM
        id_to_inc: Dict[str, float] = {}
        VT = V.T  # (D, M)
        denom = float(args.batch_size + 1)
        for X, idx, ids in tqdm(
            iter_train_chunks(train_dir), desc=f"ckpt {ckpt_num} train chunks"
        ):
            # X: (n_chunk, D), already normalized
            inc = (X @ VT).mean(dim=1) / denom  # (n_chunk,)
            inc_list = inc.tolist()
            if ids is not None and len(ids) == len(inc_list):
                for k, v in zip(ids, inc_list):
                    id_to_inc[str(k)] = float(v)
            elif idx is not None and len(idx) == len(inc_list):
                # fallback to positional index if ids missing
                for pos, v in zip(idx.tolist(), inc_list):
                    id_to_inc[str(pos)] = float(v)
            else:
                # last resort: assign by running counter
                start = len(id_to_inc)
                for offset, v in enumerate(inc_list):
                    id_to_inc[str(start + offset)] = float(v)

        # Append current checkpoint values to per-id lists
        for iid in all_ids:
            id_to_O[iid].append(o_b)
            inc_val = id_to_inc.get(iid, 0.0)
            id_to_Oprime[iid].append(o_p + inc_val)

    # Save final per-instance lists
    torch.save(id_to_O, os.path.join(args.output_path, "O_by_id.pt"))
    torch.save(id_to_Oprime, os.path.join(args.output_path, "Oprime_by_id.pt"))


if __name__ == "__main__":
    main()
