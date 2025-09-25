import json
import os
from hashlib import md5  # noqa: F401 (kept for future use)
from typing import Iterable, List, Optional

import torch
import torch.nn.functional as F
from functorch import grad, make_functional_with_buffers, vmap  # noqa: F401 (kept for future use)
from peft import PeftModel
from torch import Tensor
from torch.nn.functional import normalize
from tqdm import tqdm
from trak.projectors import BasicProjector, CudaProjector, ProjectionType
from transformers import RobertaModel


def prepare_batch(batch, device=torch.device("cuda:0")):
    """Move the batch to the device."""
    for key in batch:
        batch[key] = batch[key].to(device)


def get_max_saved_index(output_dir: str, prefix="reps") -> int:
    """
    Retrieve the highest index for which the data (either representation or gradients) has been stored.

    Args:
        output_dir (str): The output directory.
        prefix (str, optional): The prefix of the files, [reps | grads]. Defaults to "reps".

    Returns:
        int: The maximum representation index, or -1 if no index is found.
    """

    files = [file for file in os.listdir(output_dir) if file.startswith(prefix)]
    index = [
        int(file.split(".")[0].split("-")[1]) for file in files
    ]  # e.g., output_dir/reps-100.pt
    return max(index) if len(index) > 0 else -1


def get_output(
    model,
    weights: Iterable[Tensor],
    buffers: Iterable[Tensor],
    input_ids=None,
    attention_mask=None,
    labels=None,
) -> Tensor:
    logits = model(
        weights, buffers, *(input_ids.unsqueeze(0), attention_mask.unsqueeze(0))
    ).logits
    labels = labels.unsqueeze(0)
    loss_fct = F.cross_entropy
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    loss = loss_fct(
        shift_logits.view(-1, shift_logits.shape[-1]), shift_labels.view(-1)
    )
    return loss


def get_trak_projector(device: torch.device):
    """Get trak projectors (see https://github.com/MadryLab/trak for details)"""
    try:
        num_sms = torch.cuda.get_device_properties(device.index).multi_processor_count
        import fast_jl

        # test run to catch at init time if projection goes through
        fast_jl.project_rademacher_8(
            torch.zeros(8, 1_000, device=device), 512, 0, num_sms
        )
        projector = CudaProjector
        print("Using CudaProjector")
    except Exception:
        projector = BasicProjector
        print("Using BasicProjector")
    return projector


def get_number_of_params(model):
    """Make sure that only lora parameters require gradients in peft models."""
    if isinstance(model, PeftModel):
        names = [
            n
            for n, p in model.named_parameters()
            if p.requires_grad and "lora" not in n
        ]
        assert len(names) == 0
    num_params = sum([p.numel() for p in model.parameters() if p.requires_grad])
    print(f"Total number of parameters that require gradients: {num_params}")
    return num_params


def obtain_gradients(model, batch):
    """obtain gradients."""
    loss = model(**batch).loss
    loss.backward()
    vectorized_grads = torch.cat(
        [p.grad.view(-1) for p in model.parameters() if p.grad is not None]
    )
    return vectorized_grads


def obtain_sign_gradients(model, batch):
    """obtain gradients with sign."""
    loss = model(**batch).loss
    loss.backward()

    # Instead of concatenating the gradients, concatenate their signs
    vectorized_grad_signs = torch.cat(
        [torch.sign(p.grad).view(-1) for p in model.parameters() if p.grad is not None]
    )

    return vectorized_grad_signs


def obtain_gradients_with_adam(model, batch, avg, avg_sq):
    """obtain gradients with adam optimizer states."""
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-08

    loss = model(**batch).loss
    loss.backward()

    vectorized_grads = torch.cat(
        [p.grad.view(-1) for n, p in model.named_parameters() if p.grad is not None]
    )

    updated_avg = beta1 * avg + (1 - beta1) * vectorized_grads
    updated_avg_sq = beta2 * avg_sq + (1 - beta2) * vectorized_grads**2
    vectorized_grads = updated_avg / torch.sqrt(updated_avg_sq + eps)

    return vectorized_grads


def prepare_optimizer_state(model, optimizer_state, device):
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    avg = torch.cat([optimizer_state[n]["exp_avg"].view(-1) for n in names])
    avg_sq = torch.cat([optimizer_state[n]["exp_avg_sq"].view(-1) for n in names])
    avg = avg.to(device)
    avg_sq = avg_sq.to(device)
    return avg, avg_sq


def _build_projectors(
    model: torch.nn.Module,
    proj_dim: List[int],
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 0,
):
    """Construct TRAK projector objects for the requested projection dimensions."""
    projector_cls = get_trak_projector(device)
    number_of_params = get_number_of_params(model)
    block_size = 128
    projector_batch_size = 16
    projectors = []
    for dim in proj_dim:
        proj = projector_cls(
            grad_dim=number_of_params,
            proj_dim=dim,
            seed=seed,
            proj_type=ProjectionType.rademacher,
            device=device,
            dtype=dtype,
            block_size=block_size,
            max_batch_size=projector_batch_size,
        )
        projectors.append(proj)
    return projectors


def collect_fine_batch_grads(
    dataloader: torch.utils.data.DataLoader,
    model: torch.nn.Module,
    output_dir: str,
    proj_dim: List[int] = [8192],
    gradient_type: str = "sgd",
    batch_size: int = 64,
    seed: int = 0,
):
    """
    Collect two independent projected batch-sum gradients (A and B) for FINE at the current checkpoint.

    Saves under: {output_dir}/dim{D}/batchA-grad.pt and batchB-grad.pt.

    Notes:
    - Uses the same TRAK projector and dtype/device as LESS.
    - Computes loss over a batch (as in HF), then scales resulting gradient by batch_size to approximate a sum of per-example grads.
    - Does not save member indices/ids; only the two projected gradient rows.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    # Build projectors
    torch.random.manual_seed(0)
    projectors = _build_projectors(model, proj_dim, device, dtype, seed=0)

    # Ensure output directory per dim exists
    output_dirs = {}
    for dim in proj_dim:
        dim_dir = os.path.join(output_dir, f"dim{dim}")
        os.makedirs(dim_dir, exist_ok=True)
        output_dirs[dim] = dim_dir

    def _sample_and_project(tag: str, rng_seed: int):
        # Deterministically select a random batch by skipping an offset based on rng_seed
        torch.manual_seed(rng_seed)
        if len(dataloader) == 0:
            raise RuntimeError(
                "Dataloader is empty; cannot sample batch for FINE grads"
            )
        offset = int(torch.randint(low=0, high=len(dataloader), size=(1,)).item())
        batch_iter = iter(dataloader)
        batch = None
        for _ in range(offset + 1):
            try:
                batch = next(batch_iter)
            except StopIteration:
                batch_iter = iter(dataloader)
                batch = next(batch_iter)

        prepare_batch(batch)
        model.zero_grad()

        if gradient_type == "adam":
            raise ValueError("FINE batch grads currently support 'sgd' or 'sign' only")

        if gradient_type == "sign":
            vectorized_grads = obtain_sign_gradients(model, batch)
        else:
            vectorized_grads = obtain_gradients(model, batch)

        # Scale average gradient to batch sum (approximation)
        if batch_size is not None and batch_size > 1:
            vectorized_grads = vectorized_grads * float(batch_size)

        # Shape to (1, grad_dim) and cast to fp16 for projection
        vectorized_grads = vectorized_grads.to(device)
        row = vectorized_grads.unsqueeze(0).to(torch.float16)

        # Project for each target dim and save one-row tensors
        for dim, proj in zip(proj_dim, projectors):
            projected = proj.project(row, model_id=0).cpu()  # shape (1, dim)
            outfile = os.path.join(output_dirs[dim], f"{tag}-grad.pt")
            torch.save(projected, outfile)

        model.zero_grad()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Two independent batches (A, B) with different seeds to encourage independence
    _sample_and_project(tag="batchA", rng_seed=seed)
    _sample_and_project(tag="batchB", rng_seed=seed + 1337)


def collect_grads(
    dataloader,
    model,
    output_dir,
    proj_dim: List[int] = [8192],
    adam_optimizer_state: Optional[dict] = None,
    gradient_type: str = "adam",
    max_samples: Optional[int] = None,
):
    """
    Collects gradients from the model during evaluation and saves them to disk.

    Args:
        dataloader (torch.utils.data.DataLoader): The data loader for evaluation dataset.
        model (torch.nn.Module): The model from which gradients will be collected.
        output_dir (str): The directory where the gradients will be saved.
        proj_dim List[int]: The dimensions of the target projectors. Each dimension will be saved in a separate folder.
        gradient_type (str): The type of gradients to collect. [adam | sign | sgd]
        adam_optimizer_state (dict): The optimizer state of adam optimizers. If None, the gradients will be collected without considering Adam optimization states.
        max_samples (int, optional): The maximum number of samples to collect. Defaults to None.
    """

    model_id = 0  # model_id is used to draft the random seed for the projectors
    block_size = 128  # fixed block size for the projectors
    projector_batch_size = 16  # batch size for the projectors
    torch.random.manual_seed(0)  # set the random seed for torch

    # More frequent saving for large datasets to avoid memory issues
    project_interval = 2  # project every 8 batches (was 16)
    save_interval = 10  # save every 40 batches (was 160)

    def _project(
        current_full_grads,
        projected_grads,
        current_full_indices,
        projected_indices,
        current_full_ids,
        projected_ids,
    ):
        current_full_grads = torch.stack(current_full_grads).to(torch.float16)
        for i, projector in enumerate(projectors):
            current_projected_grads = projector.project(
                current_full_grads, model_id=model_id
            )
            projected_grads[proj_dim[i]].append(current_projected_grads.cpu())
        # indices are the same regardless of projection dimension
        projected_indices.append(torch.tensor(current_full_indices, dtype=torch.long))
        # ids saved as-is (can be strings/ints); only if available
        if len(current_full_ids) > 0:
            projected_ids.append(list(current_full_ids))

    def _save(projected_grads, output_dirs, projected_indices, projected_ids):
        for dim in proj_dim:
            if len(projected_grads[dim]) == 0:
                continue
            projected_grads[dim] = torch.cat(projected_grads[dim])

            output_dir = output_dirs[dim]
            outfile = os.path.join(output_dir, f"grads-{count}.pt")
            torch.save(projected_grads[dim], outfile)
            print(f"Saving {outfile}, {projected_grads[dim].shape}", flush=True)
            projected_grads[dim] = []
        # save the indices once per save event (shared across dims)
        if len(projected_indices) > 0:
            all_indices = torch.cat(projected_indices)
            idx_file = os.path.join(output_dirs[proj_dim[0]], f"indices-{count}.pt")
            torch.save(all_indices, idx_file)
            projected_indices.clear()
        # save ids if present
        if len(projected_ids) > 0:
            # flatten list of lists
            all_ids = []
            for chunk in projected_ids:
                all_ids.extend(chunk)
            id_file = os.path.join(output_dirs[proj_dim[0]], f"ids-{count}.pt")
            torch.save(all_ids, id_file)
            projected_ids.clear()

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    # prepare optimization states
    if gradient_type == "adam":
        assert adam_optimizer_state is not None
        # first and second moment estimates
        m, v = prepare_optimizer_state(model, adam_optimizer_state, device)

    projector = get_trak_projector(device)
    number_of_params = get_number_of_params(model)

    # never made it work sadly
    # fmodel, params, buffers = make_functional_with_buffers(model)
    # grads_loss = torch.func.grad(get_output, has_aux=False, argnums=1)

    # initialize a project for each target projector dimension
    projectors = []
    for dim in proj_dim:
        proj = projector(
            grad_dim=number_of_params,
            proj_dim=dim,
            seed=0,
            proj_type=ProjectionType.rademacher,
            device=device,
            dtype=dtype,
            block_size=block_size,
            max_batch_size=projector_batch_size,
        )
        projectors.append(proj)

    count = 0

    # set up a output directory for each dimension
    output_dirs = {}
    for dim in proj_dim:
        output_dir_per_dim = os.path.join(output_dir, f"dim{dim}")
        output_dirs[dim] = output_dir_per_dim
        os.makedirs(output_dir_per_dim, exist_ok=True)

    # max index for each dimension
    max_index = min(get_max_saved_index(output_dirs[dim], "grads") for dim in proj_dim)

    # projected_gradients
    full_grads = []  # full gradients
    full_indices: List[int] = []  # original indices aligned with full_grads
    full_ids: List[object] = []  # original ids aligned with full_grads (optional)
    projected_grads = {dim: [] for dim in proj_dim}  # projected gradients
    projected_indices: List[torch.Tensor] = []  # accumulated indices chunks
    projected_ids: List[List[object]] = []  # accumulated ids chunks

    # Attempt to access orig_index from the underlying dataset when available
    dataset_orig_indices = None
    dataset_orig_ids = None
    try:
        if (
            hasattr(dataloader, "dataset")
            and "orig_index" in dataloader.dataset.column_names
        ):
            dataset_orig_indices = dataloader.dataset["orig_index"]
        if (
            hasattr(dataloader, "dataset")
            and "orig_id" in dataloader.dataset.column_names
        ):
            dataset_orig_ids = dataloader.dataset["orig_id"]
    except Exception:
        dataset_orig_indices = None
        dataset_orig_ids = None

    seen_examples = 0

    for batch in tqdm(dataloader, total=len(dataloader)):
        prepare_batch(batch)
        count += 1

        if count <= max_index:
            print("skipping count", count)
            continue

        if gradient_type == "adam":
            if count == 1:
                print("Using Adam gradients")
            vectorized_grads = obtain_gradients_with_adam(model, batch, m, v)
        elif gradient_type == "sign":
            if count == 1:
                print("Using Sign gradients")
            vectorized_grads = obtain_sign_gradients(model, batch)
        else:
            if count == 1:
                print("Using SGD gradients")
            vectorized_grads = obtain_gradients(model, batch)

        # add the gradients to the full_grads
        full_grads.append(vectorized_grads)
        # track original index for this example (assumes batch_size=1 for grad collection)
        if dataset_orig_indices is not None:
            full_indices.append(int(dataset_orig_indices[seen_examples]))
        else:
            full_indices.append(seen_examples)
        # track original id if available
        if dataset_orig_ids is not None:
            full_ids.append(dataset_orig_ids[seen_examples])
        else:
            # if not available, keep list empty (we won't save ids files)
            pass
        seen_examples += 1
        model.zero_grad()

        if count % project_interval == 0:
            _project(
                full_grads,
                projected_grads,
                full_indices,
                projected_indices,
                full_ids,
                projected_ids,
            )
            full_grads = []
            full_indices = []
            full_ids = []

        if count % save_interval == 0:
            _save(projected_grads, output_dirs, projected_indices, projected_ids)
            # Clear GPU cache after saving to free memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if max_samples is not None and count == max_samples:
            break

    if len(full_grads) > 0:
        _project(
            full_grads,
            projected_grads,
            full_indices,
            projected_indices,
            full_ids,
            projected_ids,
        )
        full_grads = []
        full_indices = []
        full_ids = []

    for dim in proj_dim:
        _save(projected_grads, output_dirs, projected_indices, projected_ids)

    torch.cuda.empty_cache()
    # Skip merge step to avoid OOM - individual gradient files will be used directly
    # for dim in proj_dim:
    #     output_dir = output_dirs[dim]
    #     merge_and_normalize_info(output_dir, prefix="grads")
    #     merge_info(output_dir, prefix="grads")

    print("Finished")


def merge_and_normalize_info(output_dir: str, prefix="reps"):
    """Merge and normalize the representations and gradients into a single file."""
    info = os.listdir(output_dir)
    info = [file for file in info if file.startswith(prefix)]
    # Sort the files in ascending order
    info.sort(key=lambda x: int(x.split(".")[0].split("-")[1]))
    merged_data = []
    for file in info:
        data = torch.load(os.path.join(output_dir, file))
        normalized_data = normalize(data, dim=1)
        merged_data.append(normalized_data)
    merged_data = torch.cat(merged_data, dim=0)

    output_file = os.path.join(output_dir, "all_orig.pt")
    torch.save(merged_data, output_file)
    print(
        f"Saving the normalized {prefix} (Shape: {merged_data.shape}) to {output_file}."
    )


def merge_info(output_dir: str, prefix="reps"):
    """Merge the representations and gradients into a single file without normalization."""
    info = os.listdir(output_dir)
    info = [file for file in info if file.startswith(prefix)]
    # Sort the files in ascending order
    info.sort(key=lambda x: int(x.split(".")[0].split("-")[1]))
    merged_data = []
    for file in info:
        data = torch.load(os.path.join(output_dir, file))
        merged_data.append(data)
    merged_data = torch.cat(merged_data, dim=0)

    output_file = os.path.join(output_dir, "all_unormalized.pt")
    torch.save(merged_data, output_file)
    print(
        f"Saving the unnormalized {prefix} (Shape: {merged_data.shape}) to {output_file}."
    )


def collect_reps(
    dataloader: torch.utils.data.DataLoader,
    model: torch.nn.Module,
    output_dir: str,
    max_samples: Optional[int] = None,
):
    """
    Collects representations from a dataloader using a given model and saves them to the output directory.

    Args:
        dataloader (torch.utils.data.DataLoader): The dataloader containing the input data.
        model (torch.nn.Module): The model used to compute the representations.
        output_dir (str): The directory where the representations will be saved.
        max_samples (int, optional): The maximum number of samples to collect. Defaults to None.
    """

    all_reps = []
    count = 0
    save_interval = 160  # save every 160 batches

    device = next(model.parameters()).device  # only works for single gpu
    max_index = get_max_saved_index(output_dir, prefix="reps")

    for batch in tqdm(dataloader):
        count += 1
        if count <= max_index:
            print("skipping count", count)
            continue

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        with torch.inference_mode():
            if isinstance(model, RobertaModel):
                reps = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    return_dict=True,
                ).pooler_output
            else:
                hidden_states = model(
                    input_ids,
                    labels=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                ).hidden_states
                ids = torch.arange(len(input_ids), device=input_ids.device)
                pos = attention_mask.sum(dim=1) - 1
                reps = hidden_states[-1][ids, pos]

            all_reps.append(reps.cpu())
            if count % save_interval == 0:
                all_reps = torch.cat(all_reps)
                outfile = os.path.join(output_dir, f"reps-{count}.pt")
                torch.save(all_reps, outfile)
                all_reps = []
                print(f"Saving {outfile}")

            if max_samples is not None and count >= max_samples:
                break

    if len(all_reps) > 0:
        all_reps = torch.cat(all_reps)
        outfile = os.path.join(output_dir, f"reps-{count}.pt")
        torch.save(all_reps, outfile)
        print(f"Saving {outfile}")

    torch.cuda.empty_cache()
    merge_and_normalize_info(output_dir, prefix="reps")

    print("Finished")


def get_loss(
    dataloader: torch.utils.data.DataLoader,
    model: torch.nn.Module,
    output_dir: str,
):
    """Get the loss of the model on the given dataset."""
    total_loss = 0
    total_tokens = 0
    for batch in tqdm(dataloader):
        prepare_batch(batch)
        num_token = (batch["labels"] != -100).sum()
        with torch.inference_mode():
            loss = model(**batch).loss * num_token
        total_loss += loss.item()
        total_tokens += num_token.item()

    print(f"Loss: {total_loss / total_tokens}")
    result = {"num_tokens": total_tokens, "loss": (total_loss / total_tokens)}
    with open(os.path.join(output_dir, "loss.txt"), "w") as f:
        f.write(json.dumps(result, indent=4))
