import argparse
import os
import torch
from torch.nn.functional import normalize
from tqdm import tqdm

argparser = argparse.ArgumentParser(
    description="Script for selecting the data for training (custom version with metadata)"
)
argparser.add_argument(
    "--gradient_path",
    type=str,
    default="{} ckpt{}",
    help="The path to the gradient file",
)
argparser.add_argument(
    "--train_file_names", type=str, nargs="+", help="The name of the training file"
)
argparser.add_argument(
    "--ckpts", type=str, nargs="+", help="Checkpoint numbers or identifiers."
)
argparser.add_argument(
    "--checkpoint_weights", type=float, nargs="+", help="checkpoint weights"
)
argparser.add_argument(
    "--target_task_names", type=str, nargs="+", help="The name of the target tasks"
)
argparser.add_argument(
    "--validation_gradient_path",
    type=str,
    default="{} ckpt{}",
    help="The path to the validation gradient file",
)
argparser.add_argument(
    "--output_path", type=str, default="selected_data", help="The path to the output"
)
argparser.add_argument(
    "--batch_size",
    type=int,
    default=1000,
    help="Batch size for processing individual gradient files",
)

args = argparser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_gradients_with_metadata(grad_dir, prefix="grads", normalize_grads=True):
    """Load gradients with metadata about original instance indices and optional ids"""
    if not os.path.exists(grad_dir):
        print(f"Directory not found: {grad_dir}")
        return None, None

    files = [
        f for f in os.listdir(grad_dir) if f.startswith(prefix) and f.endswith(".pt")
    ]
    if not files:
        print(f"No gradient files found in {grad_dir}")
        return None, None

    # Sort files by number
    files.sort(key=lambda x: int(x.split(".")[0].split("-")[1]))

    # Optional metadata files
    idx_files = [
        f
        for f in os.listdir(grad_dir)
        if f.startswith("indices-") and f.endswith(".pt")
    ]
    idx_files.sort(key=lambda x: int(x.split(".")[0].split("-")[1]))
    id_files = [
        f for f in os.listdir(grad_dir) if f.startswith("ids-") and f.endswith(".pt")
    ]
    id_files.sort(key=lambda x: int(x.split(".")[0].split("-")[1]))

    print(f"Loading {len(files)} gradient files from {grad_dir}")

    gradients = []
    instance_indices = []  # Track original row indices
    instance_ids = []  # Track original ids if available
    current_instance_idx = 0

    for i, file in enumerate(tqdm(files, desc="Loading gradient files")):
        file_path = os.path.join(grad_dir, file)
        data = torch.load(file_path)

        # Normalize if requested
        if normalize_grads:
            data = normalize(data, dim=1)

        gradients.append(data)

        # Track instance indices for this batch
        batch_size = data.shape[0]
        if idx_files and i < len(idx_files):
            idx_path = os.path.join(grad_dir, idx_files[i])
            try:
                batch_indices = torch.load(idx_path).tolist()
            except Exception:
                batch_indices = list(
                    range(current_instance_idx, current_instance_idx + batch_size)
                )
        else:
            batch_indices = list(
                range(current_instance_idx, current_instance_idx + batch_size)
            )
        instance_indices.extend(batch_indices)

        # Load ids if present
        if id_files and i < len(id_files):
            id_path = os.path.join(grad_dir, id_files[i])
            try:
                batch_ids = torch.load(id_path)
                if isinstance(batch_ids, torch.Tensor):
                    batch_ids = batch_ids.tolist()
                instance_ids.extend(batch_ids)
            except Exception:
                pass

        current_instance_idx += batch_size

    # Concatenate all gradients
    merged_gradients = torch.cat(gradients, dim=0)
    print(f"Loaded gradients shape: {merged_gradients.shape}")
    print(f"Instance indices range: {min(instance_indices)} to {max(instance_indices)}")

    # Return both indices and ids (ids may be None)
    if len(instance_ids) == merged_gradients.shape[0]:
        return merged_gradients, (instance_indices, instance_ids)
    return merged_gradients, (instance_indices, None)


def calculate_influence_score(
    training_info: torch.Tensor, validation_info: torch.Tensor
):
    """Calculate the influence score.

    Args:
        training_info (torch.Tensor): training info (gradients/representations) stored in a tensor of shape N x N_DIM
        validation_info (torch.Tensor): validation info (gradients/representations) stored in a tensor of shape N_VALID x N_DIM
    """
    # N x N_VALID
    influence_scores = torch.matmul(training_info, validation_info.transpose(0, 1))
    return influence_scores


# Renormalize the checkpoint weights
if sum(args.checkpoint_weights) != 1:
    s = sum(args.checkpoint_weights)
    args.checkpoint_weights = [i / s for i in args.checkpoint_weights]

print(f"Using device: {device}")
print(f"Checkpoint weights (normalized): {args.checkpoint_weights}")

# Calculate the influence score for each validation task
for target_task_name in args.target_task_names:
    print(f"\nProcessing target task: {target_task_name}")

    for train_file_name in args.train_file_names:
        print(f"  Processing training file: {train_file_name}")
        influence_score = 0
        training_instance_indices = None
        training_instance_ids = None

        for i, ckpt in enumerate(args.ckpts):
            print(f"    Processing checkpoint: {ckpt}")

            # Load validation gradients
            validation_path = args.validation_gradient_path.format(
                ckpt, target_task_name
            )
            if os.path.isdir(validation_path):
                # Use individual files instead of all_orig.pt
                validation_grad_dir = validation_path
            else:
                validation_grad_dir = validation_path

            print(f"      Loading validation gradients from: {validation_grad_dir}")
            if not os.path.exists(validation_grad_dir):
                print(
                    f"      WARNING: Validation path does not exist: {validation_grad_dir}"
                )
                continue

            # Load validation gradients (usually much smaller, so load directly)
            validation_info, validation_meta = load_gradients_with_metadata(
                validation_grad_dir, normalize_grads=True
            )
            if validation_info is None:
                continue

            validation_info = validation_info.to(device).float()
            print(f"      Validation info shape: {validation_info.shape}")

            # Load training gradients
            gradient_path = args.gradient_path.format(ckpt, train_file_name)
            if os.path.isdir(gradient_path):
                # Use individual files instead of all_orig.pt
                training_grad_dir = gradient_path
            else:
                training_grad_dir = gradient_path

            print(f"      Loading training gradients from: {training_grad_dir}")
            if not os.path.exists(training_grad_dir):
                print(
                    f"      WARNING: Training path does not exist: {training_grad_dir}"
                )
                continue

            # Load training gradients with metadata
            training_info, training_meta = load_gradients_with_metadata(
                training_grad_dir, normalize_grads=True
            )
            if training_info is None:
                continue

            training_info = training_info.to(device).float()
            print(f"      Training info shape: {training_info.shape}")

            current_training_indices, current_training_ids = training_meta

            # Store instance indices/ids (should be the same across checkpoints)
            if training_instance_indices is None:
                training_instance_indices = current_training_indices
                training_instance_ids = current_training_ids

            # Calculate influence score for this checkpoint - PRESERVES ORIGINAL LOGIC
            checkpoint_influence = calculate_influence_score(
                training_info=training_info, validation_info=validation_info
            )
            influence_score += args.checkpoint_weights[i] * checkpoint_influence
            print(f"      Checkpoint influence shape: {checkpoint_influence.shape}")
            print(f"      Weight (LR): {args.checkpoint_weights[i]}")

            # Clear memory
            del training_info, validation_info, checkpoint_influence
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

        # For custom tasks, we don't have subtasks, so we just take the mean across validation examples
        if influence_score.numel() > 0:
            # Take mean across validation examples (dimension 1) - PRESERVES ORIGINAL LOGIC
            influence_score = influence_score.mean(dim=1)
            print(f"  Final influence score shape: {influence_score.shape}")

            # Create influence mapping with original instance indices
            influence_mapping = {
                original_idx: score.item()
                for original_idx, score in zip(
                    training_instance_indices, influence_score
                )
            }

            # If ids are available, also create an id-based mapping
            if training_instance_ids is not None and len(training_instance_ids) == len(
                influence_score
            ):
                influence_mapping_by_id = {
                    str(original_id): score.item()
                    for original_id, score in zip(
                        training_instance_ids, influence_score
                    )
                }
            else:
                influence_mapping_by_id = None

            # Save influence scores with metadata
            output_dir = os.path.join(args.output_path, target_task_name)
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)

            # Save raw influence scores
            output_file = os.path.join(
                args.output_path,
                target_task_name,
                f"{train_file_name}_influence_score.pt",
            )
            torch.save(influence_score, output_file)

            # Save influence mapping with original indices
            mapping_file = os.path.join(
                args.output_path,
                target_task_name,
                f"{train_file_name}_influence_mapping.pt",
            )
            torch.save(influence_mapping, mapping_file)

            # Save id-based mapping if available
            if influence_mapping_by_id is not None:
                mapping_id_file = os.path.join(
                    args.output_path,
                    target_task_name,
                    f"{train_file_name}_influence_mapping_by_id.pt",
                )
                torch.save(influence_mapping_by_id, mapping_id_file)

            print(f"  Saved influence score to {output_file}")
            print(f"  Saved influence mapping to {mapping_file}")
            if influence_mapping_by_id is not None:
                print(f"  Saved id-based influence mapping to {mapping_id_file}")
            print(
                f"  Influence mapping covers {len(influence_mapping)} original instances"
            )
        else:
            print(f"  WARNING: No influence scores calculated for {train_file_name}")

print("\nMatching completed!")
