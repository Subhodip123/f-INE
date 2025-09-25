import argparse
import os
import torch
from torch.nn.functional import normalize
from tqdm import tqdm
import gc

argparser = argparse.ArgumentParser(
    description="Script for selecting the data for training (custom version with metadata) - OOM optimized with chunking"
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
argparser.add_argument(
    "--chunk_size",
    type=int,
    default=10000,
    help="Number of training examples to process in each chunk",
)

args = argparser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_memory_usage():
    """Get current GPU memory usage in GB"""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024**3
    return 0


def clear_memory():
    """Clear GPU memory"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def get_gradient_file_info(grad_dir, prefix="grads"):
    """Get information about gradient files without loading them"""
    if not os.path.exists(grad_dir):
        print(f"Directory not found: {grad_dir}")
        return None, None, None, None

    files = [
        f for f in os.listdir(grad_dir) if f.startswith(prefix) and f.endswith(".pt")
    ]
    if not files:
        print(f"No gradient files found in {grad_dir}")
        return None, None, None, None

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

    print(f"Found {len(files)} gradient files in {grad_dir}")

    # Load metadata to get total count and indices
    instance_indices = []
    instance_ids = []
    current_instance_idx = 0

    for i, file in enumerate(tqdm(files, desc="Loading metadata")):
        file_path = os.path.join(grad_dir, file)
        # Load just to get shape, then immediately delete
        data = torch.load(file_path, map_location="cpu")
        batch_size = data.shape[0]
        del data  # Free immediately

        # Load indices
        if idx_files and i < len(idx_files):
            idx_path = os.path.join(grad_dir, idx_files[i])
            try:
                batch_indices = torch.load(idx_path, map_location="cpu").tolist()
            except Exception:
                batch_indices = list(
                    range(current_instance_idx, current_instance_idx + batch_size)
                )
        else:
            batch_indices = list(
                range(current_instance_idx, current_instance_idx + batch_size)
            )
        instance_indices.extend(batch_indices)

        # Load ids
        if id_files and i < len(id_files):
            id_path = os.path.join(grad_dir, id_files[i])
            try:
                batch_ids = torch.load(id_path, map_location="cpu")
                if isinstance(batch_ids, torch.Tensor):
                    batch_ids = batch_ids.tolist()
                instance_ids.extend(batch_ids)
            except Exception:
                pass

        current_instance_idx += batch_size

    print(f"Total training examples: {len(instance_indices)}")
    print(f"Instance indices range: {min(instance_indices)} to {max(instance_indices)}")

    return (
        files,
        (instance_indices, instance_ids if instance_ids else None),
        idx_files,
        id_files,
    )


def load_gradient_chunk(
    grad_dir, files, idx_files, id_files, chunk_start, chunk_size, normalize_grads=True
):
    """Load a specific chunk of gradients from files"""
    gradients = []
    instance_indices = []
    instance_ids = []
    current_global_idx = 0
    chunk_end = chunk_start + chunk_size

    print(f"Loading gradient chunk: {chunk_start} to {chunk_end - 1}")

    for i, file in enumerate(files):
        if current_global_idx >= chunk_end:
            break

        file_path = os.path.join(grad_dir, file)
        data = torch.load(file_path, map_location="cpu")
        file_size = data.shape[0]

        # Check if this file overlaps with our chunk
        file_start = current_global_idx
        file_end = current_global_idx + file_size

        if file_end > chunk_start and file_start < chunk_end:
            # Calculate which part of this file we need
            start_in_file = max(0, chunk_start - file_start)
            end_in_file = min(file_size, chunk_end - file_start)

            # Extract the relevant part
            chunk_data = data[start_in_file:end_in_file]

            if normalize_grads:
                chunk_data = normalize(chunk_data, dim=1)

            gradients.append(chunk_data)

            # Get corresponding indices and ids
            if idx_files and i < len(idx_files):
                idx_path = os.path.join(grad_dir, idx_files[i])
                try:
                    file_indices = torch.load(idx_path, map_location="cpu").tolist()
                    chunk_indices = file_indices[start_in_file:end_in_file]
                except Exception:
                    chunk_indices = list(
                        range(file_start + start_in_file, file_start + end_in_file)
                    )
            else:
                chunk_indices = list(
                    range(file_start + start_in_file, file_start + end_in_file)
                )

            instance_indices.extend(chunk_indices)

            # Get corresponding ids
            if id_files and i < len(id_files):
                id_path = os.path.join(grad_dir, id_files[i])
                try:
                    file_ids = torch.load(id_path, map_location="cpu")
                    if isinstance(file_ids, torch.Tensor):
                        file_ids = file_ids.tolist()
                    chunk_ids = file_ids[start_in_file:end_in_file]
                    instance_ids.extend(chunk_ids)
                except Exception:
                    pass

        current_global_idx += file_size
        del data  # Free memory immediately

    if gradients:
        merged_gradients = torch.cat(gradients, dim=0)
        print(f"Loaded chunk shape: {merged_gradients.shape}")
        return merged_gradients, instance_indices, instance_ids
    else:
        return None, [], []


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
print(f"Chunk size: {args.chunk_size}")

# Calculate the influence score for each validation task
for target_task_name in args.target_task_names:
    print(f"\nProcessing target task: {target_task_name}")

    for train_file_name in args.train_file_names:
        print(f"  Processing training file: {train_file_name}")
        training_instance_indices = None
        training_instance_ids = None
        total_training_examples = 0

        for i, ckpt in enumerate(args.ckpts):
            print(f"    Processing checkpoint: {ckpt}")

            # Load validation gradients (usually much smaller, so load directly)
            validation_path = args.validation_gradient_path.format(
                ckpt, target_task_name
            )
            if os.path.isdir(validation_path):
                validation_grad_dir = validation_path
            else:
                validation_grad_dir = validation_path

            print(f"      Loading validation gradients from: {validation_grad_dir}")
            if not os.path.exists(validation_grad_dir):
                print(
                    f"      WARNING: Validation path does not exist: {validation_grad_dir}"
                )
                continue

            # Load validation gradients directly (they're usually small)
            validation_files, validation_meta, val_idx_files, val_id_files = (
                get_gradient_file_info(validation_grad_dir)
            )
            if validation_files is None:
                continue

            # Load all validation gradients at once (they're small)
            validation_gradients = []
            for file in validation_files:
                file_path = os.path.join(validation_grad_dir, file)
                data = torch.load(file_path, map_location="cpu")
                data = normalize(data, dim=1)  # Always normalize validation gradients
                validation_gradients.append(data)

            validation_info = torch.cat(validation_gradients, dim=0).to(device).float()
            del validation_gradients
            clear_memory()

            print(f"      Validation info shape: {validation_info.shape}")

            # Load training gradients
            gradient_path = args.gradient_path.format(ckpt, train_file_name)
            if os.path.isdir(gradient_path):
                training_grad_dir = gradient_path
            else:
                training_grad_dir = gradient_path

            print(f"      Loading training gradients from: {training_grad_dir}")
            if not os.path.exists(training_grad_dir):
                print(
                    f"      WARNING: Training path does not exist: {training_grad_dir}"
                )
                continue

            # Get training file info and metadata
            training_files, training_meta, train_idx_files, train_id_files = (
                get_gradient_file_info(training_grad_dir)
            )
            if training_files is None:
                continue

            current_training_indices, current_training_ids = training_meta

            # Store instance indices/ids (should be the same across checkpoints)
            if training_instance_indices is None:
                training_instance_indices = current_training_indices
                training_instance_ids = current_training_ids
                total_training_examples = len(training_instance_indices)

            # Initialize influence score accumulator for this checkpoint
            checkpoint_influence_scores = torch.zeros(
                total_training_examples, validation_info.shape[0], device=device
            )

            # Process training gradients in chunks
            for chunk_start in range(0, total_training_examples, args.chunk_size):
                chunk_end = min(chunk_start + args.chunk_size, total_training_examples)

                print(
                    f"      Processing chunk {chunk_start // args.chunk_size + 1}/{(total_training_examples - 1) // args.chunk_size + 1}"
                )
                print(f"      Memory usage before chunk: {get_memory_usage():.2f} GB")

                # Load this chunk
                training_chunk, chunk_indices, chunk_ids = load_gradient_chunk(
                    training_grad_dir,
                    training_files,
                    train_idx_files,
                    train_id_files,
                    chunk_start,
                    args.chunk_size,
                    normalize_grads=True,
                )

                if training_chunk is not None:
                    training_chunk = training_chunk.to(device).float()

                    # Calculate influence for this chunk
                    chunk_influence = calculate_influence_score(
                        training_info=training_chunk, validation_info=validation_info
                    )

                    # Store results in the correct positions
                    chunk_global_start = chunk_start
                    chunk_global_end = chunk_start + chunk_influence.shape[0]
                    checkpoint_influence_scores[chunk_global_start:chunk_global_end] = (
                        chunk_influence
                    )

                    print(f"      Chunk influence shape: {chunk_influence.shape}")
                    print(
                        f"      Memory usage after chunk: {get_memory_usage():.2f} GB"
                    )

                    # Clear memory
                    del training_chunk, chunk_influence
                    clear_memory()

            # Accumulate checkpoint influence
            if i == 0:
                influence_score = (
                    args.checkpoint_weights[i] * checkpoint_influence_scores
                )
            else:
                influence_score += (
                    args.checkpoint_weights[i] * checkpoint_influence_scores
                )

            print(
                f"      Checkpoint influence shape: {checkpoint_influence_scores.shape}"
            )
            print(f"      Weight (LR): {args.checkpoint_weights[i]}")

            # Clear memory
            del validation_info, checkpoint_influence_scores
            clear_memory()

        # For custom tasks, we don't have subtasks, so we just take the mean across validation examples
        if influence_score.numel() > 0:
            # Take mean across validation examples (dimension 1)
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
