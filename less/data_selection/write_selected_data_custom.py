#!/usr/bin/env python3
"""
Custom script to select top-k influential data points for LESS data selection.
Uses influence mapping to correctly handle filtered datasets.
"""

import argparse
import json
import os
from typing import Dict, List, Any, Optional
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm


def load_influence_mapping(
    output_path: str, target_task_names: str, train_file_names: str
) -> Dict[int, float]:
    """Load influence mapping from the output directory.
    Supports both index-based and id-based mappings.

    Searches both legacy flat naming ("<target>_<train>_...") and
    the current layout under subdir per target task ("<output>/<target>/<train>_...").
    """
    mapping_by_index: Dict[int, float] = {}
    mapping_by_id: Dict[str, float] = {}

    for target_task in target_task_names.split():
        for train_file in train_file_names.split():
            # Current layout: under target subdir
            subdir = os.path.join(output_path, target_task)
            idx_sub_path = os.path.join(subdir, f"{train_file}_influence_mapping.pt")
            id_sub_path = os.path.join(
                subdir, f"{train_file}_influence_mapping_by_id.pt"
            )

            # Legacy flat layout
            idx_flat_path = os.path.join(
                output_path, f"{target_task}_{train_file}_influence_mapping.pt"
            )
            id_flat_path = os.path.join(
                output_path, f"{target_task}_{train_file}_influence_mapping_by_id.pt"
            )

            # Load index-based mapping
            cand_idx = idx_sub_path if os.path.exists(idx_sub_path) else idx_flat_path
            if os.path.exists(cand_idx):
                print(f"Loading influence mapping from: {cand_idx}")
                mapping = torch.load(cand_idx)
                mapping_by_index.update(mapping)
            else:
                print(
                    f"Warning: Influence mapping file not found: {idx_sub_path} or {idx_flat_path}"
                )

            # Load id-based mapping
            cand_id = id_sub_path if os.path.exists(id_sub_path) else id_flat_path
            if os.path.exists(cand_id):
                print(f"Loading id-based influence mapping from: {cand_id}")
                id_mapping = torch.load(cand_id)
                mapping_by_id.update({str(k): float(v) for k, v in id_mapping.items()})

    return {"by_index": mapping_by_index, "by_id": mapping_by_id}


def load_original_dataset(train_files: str) -> List[Dict[str, Any]]:
    """Load the original training dataset."""
    dataset = []
    for train_file in train_files.split():
        if os.path.exists(train_file):
            print(f"Loading training data from: {train_file}")
            with open(train_file, "r") as f:
                for line in f:
                    if line.strip():
                        dataset.append(json.loads(line))
        else:
            print(f"Warning: Training file not found: {train_file}")

    return dataset


def select_top_k_with_mapping(
    influence_mapping_all: Dict[str, Dict],
    original_dataset: List[Dict[str, Any]],
    max_samples: Optional[int] = None,
    percentage: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Select top-k most influential data points using influence mapping.
    Prefer id-based mapping when available; otherwise fall back to index-based mapping.
    """

    mapping_by_index: Dict[int, float] = influence_mapping_all.get("by_index", {})
    mapping_by_id: Dict[str, float] = influence_mapping_all.get("by_id", {})

    if not mapping_by_index and not mapping_by_id:
        print("No influence mapping found!")
        return [], []

    # Build lookup for ids in the original dataset if present
    id_to_row: Dict[str, int] = {}
    if (
        original_dataset
        and isinstance(original_dataset[0], dict)
        and "id" in original_dataset[0]
    ):
        for i, ex in enumerate(original_dataset):
            if "id" in ex:
                id_to_row[str(ex["id"])] = i

    # Select mapping to use: prefer id-based when both exist and ids are available in dataset
    if mapping_by_id and id_to_row:
        items = mapping_by_id.items()
        # Sort by influence score (descending)
        sorted_instances = sorted(items, key=lambda x: x[1], reverse=True)
        resolver = lambda key: id_to_row.get(str(key), None)
    else:
        # Fallback to index-based mapping
        items = mapping_by_index.items()
        sorted_instances = sorted(items, key=lambda x: x[1], reverse=True)
        resolver = lambda idx: idx if isinstance(idx, int) else None

    # Determine how many to select
    if max_samples is not None:
        num_to_select = min(max_samples, len(sorted_instances))
    elif percentage is not None:
        num_to_select = int(len(sorted_instances) * percentage)
    else:
        num_to_select = len(sorted_instances)

    print(f"Selecting top {num_to_select} out of {len(sorted_instances)} instances")

    # Select top instances
    selected_instances = []
    selected_indices = []

    for key, _ in sorted_instances[:num_to_select]:
        row_idx = resolver(key)
        if row_idx is not None and 0 <= row_idx < len(original_dataset):
            selected_instances.append(original_dataset[row_idx])
            selected_indices.append(row_idx)
        else:
            print("WARNING: Could not resolve item in original dataset for key:", key)

    print(f"Successfully selected {len(selected_instances)} instances")
    return selected_instances, selected_indices


def save_selected_data(
    selected_instances: List[Dict[str, Any]],
    output_path: str,
    target_task_names: str,
    train_file_names: str,
    selected_indices: List[int],
    influence_mapping_all: Dict[str, Dict],
    percentage: float,
) -> None:
    """Save selected data and metadata."""

    # Create output directory
    for target_task in target_task_names.split():
        task_dir = os.path.join(output_path, target_task)
        os.makedirs(task_dir, exist_ok=True)

        # Save selected instances
        output_file = os.path.join(task_dir, f"top_p{percentage:.4f}.jsonl")

        with open(output_file, "w") as f:
            for instance in selected_instances:
                f.write(json.dumps(instance) + "\n")

        print(f"Selected data saved to: {output_file}")

        # Save selection summary
        mapping_by_index = influence_mapping_all.get("by_index", {})
        mapping_by_id = influence_mapping_all.get("by_id", {})

        summary = {
            "target_task": target_task,
            "train_file": train_file_names,
            "total_instances": len(selected_instances),
            "percentage": percentage,
            "selected_indices": selected_indices,
            "influence_scores_by_index": {
                str(idx): mapping_by_index.get(idx, 0.0) for idx in selected_indices
            },
            "has_id_mapping": bool(mapping_by_id),
        }

        summary_file = os.path.join(task_dir, "selection_summary.json")
        with open(summary_file, "w") as f:
            json.dump(summary, f, indent=2)

        print(f"Selection summary saved to: {summary_file}")

        # If id mapping exists, also write full id->score mapping as JSONL for convenience
        if mapping_by_id:
            mapping_jsonl = os.path.join(
                task_dir, f"{train_file_names}_influence_mapping_by_id.jsonl"
            )
            try:
                full_sorted = sorted(
                    mapping_by_id.items(), key=lambda kv: kv[1], reverse=True
                )
                with open(mapping_jsonl, "w") as f:
                    for iid, score in full_sorted:
                        f.write(
                            json.dumps({"id": str(iid), "score": float(score)}) + "\n"
                        )
                print(f"Full id-based mapping saved to: {mapping_jsonl}")
            except Exception as e:
                print(f"Warning: failed to write id-based mapping JSONL: {e}")

        # Save sorted scores for analysis (index-based fallback)
        sorted_scores = sorted(
            [(idx, mapping_by_index.get(idx, 0.0)) for idx in selected_indices],
            key=lambda x: x[1],
            reverse=True,
        )

        sorted_file = os.path.join(task_dir, "sorted.csv")
        with open(sorted_file, "w") as f:
            f.write("index,influence_score\n")
            for idx, score in sorted_scores:
                f.write(f"{idx},{score}\n")

        print(f"Sorted scores saved to: {sorted_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Select top-k influential data points using influence mapping"
    )
    parser.add_argument(
        "--target_task_names", type=str, required=True, help="Target task names"
    )
    parser.add_argument(
        "--train_file_names", type=str, required=True, help="Training file names"
    )
    parser.add_argument(
        "--train_files", type=str, required=True, help="Path to training files"
    )
    parser.add_argument(
        "--output_path", type=str, required=True, help="Output directory"
    )
    parser.add_argument(
        "--max_samples", type=int, help="Maximum number of samples to select"
    )
    parser.add_argument("--percentage", type=float, help="Percentage of data to select")

    args = parser.parse_args()

    print("Loading influence mapping...")
    influence_mapping = load_influence_mapping(
        args.output_path, args.target_task_names, args.train_file_names
    )

    print("Loading original dataset...")
    original_dataset = load_original_dataset(args.train_files)

    print("Selecting top-k instances...")
    selected_instances, selected_indices = select_top_k_with_mapping(
        influence_mapping, original_dataset, args.max_samples, args.percentage
    )

    print("Saving selected data...")
    save_selected_data(
        selected_instances,
        args.output_path,
        args.target_task_names,
        args.train_file_names,
        selected_indices,
        influence_mapping,
        args.percentage or 0.1,
    )

    print("Data selection completed!")


if __name__ == "__main__":
    main()
