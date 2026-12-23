"""Optional PyTorch hooks for Hugging Face causal language models.

Hooks attach only to the feed-forward output projection. Modules may be
frozen. This adapter targets a single, dense, unsharded floating-point model.
It does not edit packed quantized weights, fused custom kernels or detached
activation caches. Use a dedicated evaluation model with no concurrent calls.
"""
from contextlib import contextmanager
import numpy as np

_PATHS = {
    "gpt_neox": ("gpt_neox", "layers", "dense_4h_to_h"),
    "gpt2": ("transformer", "h", "c_proj"),
    "llama": ("model", "layers", "down_proj"),
    "qwen2": ("model", "layers", "down_proj"),
    "qwen3": ("model", "layers", "down_proj"),
    "gemma": ("model", "layers", "down_proj"),
    "gemma2": ("model", "layers", "down_proj"),
    "phi3": ("model", "layers", "down_proj"),
    "olmo2": ("model", "layers", "down_proj"),
    "internlm2": ("model", "layers", "down_proj"),
    "mistral": ("model", "layers", "down_proj"),
}


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Install fsp-toolkit[hf] for PyTorch hooks") from exc
    return torch


def projection(model, layer=-1):
    """Return the output module and whether its stored weight is transposed."""
    family = getattr(getattr(model, "config", None), "model_type", None)
    if family not in _PATHS:
        raise ValueError(f"Unrecognized model type {family!r}")
    root, blocks, name = _PATHS[family]
    block = getattr(getattr(model, root), blocks)[layer]
    return getattr(block.mlp, name), family == "gpt2"


def _numpy(tensor):
    return tensor.detach().double().cpu().numpy().copy()


def weight(model, layer=-1):
    """Return a detached d-by-m NumPy copy for any supported family."""
    module, transposed = projection(model, layer)
    w = _numpy(module.weight)
    return w.T if transposed else w


@contextmanager
def capture(model, layer=-1, *, for_grad=False):
    """Temporarily capture the projection input and differentiable output."""
    module, _ = projection(model, layer)
    seen = {}
    def save(_module, inputs, output):
        if for_grad and not output.requires_grad:
            output.requires_grad_(True)
        seen.update(h=inputs[0], y=output)
    handle = module.register_forward_hook(save)
    try:
        yield seen
    finally:
        handle.remove()


def _prepare(model, batch):
    if getattr(model, "training", False):
        raise ValueError("Call model.eval() before capture or scoring")
    x, mask = batch["input_ids"], batch.get("attention_mask")
    if mask is None:
        mask = _torch().ones_like(x)
    if (x.ndim != 2 or tuple(mask.shape) != tuple(x.shape) or
            not mask.bool().any(dim=1).all().item()):
        raise ValueError("Each batch row must have valid tokens")
    return x, mask


def _forward(model, x, mask):
    positions = (mask.long().cumsum(-1)-1).clamp(min=0)
    return model(input_ids=x, attention_mask=mask, position_ids=positions,
                 use_cache=False, return_dict=True).logits


def calibration_activations(model, batches, layer=-1):
    """Return the L-by-m matrix of all nonpadding calibration activations."""
    arrays = []
    with _torch().no_grad(), capture(model, layer) as cap:
        for batch in batches:
            x, mask = _prepare(model, batch)
            _forward(model, x, mask)
            arrays.append(_numpy(cap["h"][mask.bool()]))
            cap.clear()
    if not arrays:
        raise ValueError("No calibration batches")
    return np.concatenate(arrays, axis=0)


def last_token_keys(model, batches, layer=-1):
    """Capture one final non-padding input per prompt. Return m by K columns."""
    torch = _torch()
    keys = []
    with torch.no_grad(), capture(model, layer) as cap:
        for batch in batches:
            x, mask = _prepare(model, batch)
            _forward(model, x, mask)
            n, length = x.shape
            last = (torch.arange(length, device=x.device)[None, :] * mask.bool()).amax(-1)
            keys.append(_numpy(cap["h"][torch.arange(n, device=x.device), last]))
            cap.clear()
    if not keys:
        raise ValueError("No prompt batches")
    return np.ascontiguousarray(np.concatenate(keys, axis=0).T)


def factorized_linear_weights(left, right, *, transposed=False):
    """Return (state, report) for consecutive projections, right first.

    NumPy weights use Linear layout by default. For two Conv1D projections
    use transposed=True. Copy an existing output bias to the second layer.
    Shared bias terms are excluded from parameter and MAC comparisons.
    """
    a, b = np.asarray(left), np.asarray(right)
    if (a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0] or
            min(*a.shape, *b.shape) <= 0 or a.dtype.kind not in "fiu" or
            b.dtype.kind not in "fiu" or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Require finite compatible matrices left[d,k], right[k,m]")
    d, k = a.shape
    m = b.shape[1]
    original, new = d*m, k*(m+d)
    weights = {str(i)+".weight": np.array(w.T if transposed else w, order="C", copy=True)
               for i,w in enumerate((b,a))}
    return weights, dict(rank=k, original_parameters=original, parameters=new,
                         original_macs=original, macs=new, retained_fraction=new/original,
                         savings_fraction=1-new/original, compression_ratio=original/new)


def paired_readouts(model, batch, good, bad, layer=-1, *, all_tokens=False):
    """Return signed margin activations and derivatives for adjacent pairs.

    good and bad are vectors of next-token IDs, one per prompt. By default
    extract at each prompt's final valid position for fitting. The all_tokens
    option returns flattened (H,G,sequence_id) arrays for all valid positions.
    The latter can be used to form a global derivative with a sum over each
    prompt, not by treating adjacent tokens as contrasting examples.
    """
    torch = _torch()
    x, mask = _prepare(model, batch)
    n, length = x.shape
    if n % 2:
        raise ValueError("Expected adjacent pairs of prompts")
    options = [torch.as_tensor(a, device=x.device, dtype=torch.long)
               for a in (good, bad)]
    if any(tuple(a.shape) != (n,) for a in options):
        raise ValueError("Supply one correct and one foil token per prompt")
    rows = torch.arange(n, device=x.device)
    last = (torch.arange(length, device=x.device)[None, :] * mask.long()).amax(-1)
    with torch.enable_grad(), capture(model, layer, for_grad=True) as cap:
        logits = _forward(model, x, mask)
        good, bad = options
        margins = logits[rows, last, good] - logits[rows, last, bad]
        grad, = torch.autograd.grad(margins.float().sum(), cap["y"])
        if all_tokens:
            valid = mask.bool()
            return (_numpy(cap["h"][valid]), _numpy(grad[valid]),
                    valid.nonzero()[:, 0].cpu().numpy().copy())
        return tuple(_numpy(y[rows, last]).reshape(n//2, 2, -1)
                     for y in (cap["h"], grad))


@contextmanager
def temporary_delta(model, delta, layer=-1):
    """Apply a global d-by-m update to every position and restore on exit."""
    torch = _torch()
    module, transposed = projection(model, layer)
    if model.training or not module.weight.is_floating_point():
        raise ValueError("Need a dense, floating-point evaluation model")
    with torch.no_grad():
        w = module.weight
        a = torch.as_tensor(np.ascontiguousarray(delta), device=w.device,
                            dtype=w.dtype)
        if transposed:
            a = a.T
        if tuple(a.shape) != tuple(w.shape) or not torch.isfinite(a).all().item():
            raise ValueError("Invalid patch shape or values")
        original = w.detach().clone()
    try:
        with torch.no_grad():
            w.add_(a)
        yield model
    finally:
        with torch.no_grad():
            w.copy_(original)


def full_sequence_kl(model, batches, delta, layer=-1, *, chunk=128):
    """Mean full-vocabulary forward KL on within-passage next-token positions.

    Reuse a list of calibration batches for repeated root calls. The original
    weight is restored after each call. Only adjacent pairs of valid positions
    contribute. Supply a separate batch row for every independent passage.
    """
    torch = _torch()
    total, count = 0., 0
    if chunk < 1:
        raise ValueError("Chunk size must be positive")
    with torch.no_grad():
        for batch in batches:
            x, mask = _prepare(model, batch)
            valid = mask[:, 1:].bool() & mask[:, :-1].bool()
            base = _forward(model, x, mask)[:, :-1][valid]
            with temporary_delta(model, delta, layer):
                test = _forward(model, x, mask)[:, :-1][valid]
            for i in range(0, len(base), chunk):
                a = base[i:i+chunk].double().log_softmax(-1)
                b = test[i:i+chunk].double().log_softmax(-1)
                total += (a.exp()*(a-b)).sum().item()
            count += len(base)
    if not count:
        raise ValueError("No adjacent, valid, next-token targets")
    return total / count
