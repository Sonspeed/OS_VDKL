"""Multi-expert LoRA inside the last GPT-2 blocks (OS-VDKL phase 1).

K low-rank experts sit on ``mlp.c_fc`` and ``mlp.c_proj`` of the chosen
blocks (default: the last four). Expert ``k`` computes

    y = x W + b + s * (dropout(x) A_k^T) B_k^T,      s = alpha / r

with GPT-2's Conv1D convention ``W: [in, out]``. Because the shift is a plain
low-rank update of an existing weight, expert ``k`` folds into a standard
GPT-2 exactly:

    W <- W + s * A_k^T B_k^T

so a merged checkpoint has the same 124M parameters and the tied head.

The LoRA tensors are registered on the Conv1D modules themselves
(``...mlp.c_fc.os_lora_A``) and applied by a forward hook, so the base
parameter names do not change. Which expert each row uses is read from a
router shared by all hooked modules: ``None`` (base model), an int (every row
uses that expert) or a LongTensor with one expert id per row.
"""

import math
import os
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

SIDECAR_NAME = "os_block_lora.pt"
DEFAULT_LAYERS = "last4"
DEFAULT_TARGETS = "mlp.c_fc,mlp.c_proj"


def unwrap_model(model):
    seen = set()
    while hasattr(model, "module") and model.module is not model and id(model) not in seen:
        seen.add(id(model))
        model = model.module
    return model


class ExpertRouter:
    """Shared routing state for every hooked module."""

    def __init__(self, num_experts, rank, alpha, dropout):
        self.num_experts = int(num_experts)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(rank)
        self.dropout = float(dropout)
        self.ids = None


def _blocks(model):
    model = unwrap_model(model)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise RuntimeError("OS-VDKL block LoRA expects a GPT-2 style model (transformer.h).")


def resolve_layers(spec, num_layers):
    """``"last4"`` -> the last four block indices; ``"8,9,10,11"`` -> those indices."""
    spec = str(spec).strip()
    if spec.startswith("last"):
        count = int(spec[4:])
        if count <= 0 or count > num_layers:
            raise ValueError(f"cannot take the last {count} of {num_layers} blocks")
        return list(range(num_layers - count, num_layers))
    layers = sorted({int(x) for x in spec.split(",") if x.strip()})
    for layer in layers:
        if layer < 0 or layer >= num_layers:
            raise ValueError(f"block {layer} is outside 0..{num_layers - 1}")
    return layers


def target_names(model, layers, targets):
    names = []
    for layer in layers:
        for target in str(targets).split(","):
            target = target.strip()
            if target:
                names.append(f"transformer.h.{layer}.{target}")
    return names


def _get_module(model, name):
    module = unwrap_model(model)
    for part in name.split("."):
        module = getattr(module, part)
    return module


def _conv_shape(module):
    weight = getattr(module, "weight", None)
    if weight is None or weight.dim() != 2:
        raise RuntimeError(f"{module.__class__.__name__} has no 2-D weight")
    # GPT-2 Conv1D stores [in, out]; nn.Linear stores [out, in].
    if module.__class__.__name__ == "Conv1D":
        return int(weight.shape[0]), int(weight.shape[1]), True
    return int(weight.shape[1]), int(weight.shape[0]), False


def init_expert_factors(num_experts, rank, in_features, out_features, init_scale):
    """Kaiming A per expert, and B orthogonal across experts.

    ``B_cat = [B_1 .. B_K]`` (``[out, K r]``) is drawn with
    ``orthogonal_(gain=init_scale)`` and split, so ``B_i^T B_j = 0`` for
    ``i != j`` and the experts differ from step 0.
    """
    lora_A = torch.empty(num_experts, rank, in_features, dtype=torch.float32)
    for k in range(num_experts):
        nn.init.kaiming_uniform_(lora_A[k], a=math.sqrt(5))
    b_cat = torch.empty(out_features, num_experts * rank, dtype=torch.float32)
    nn.init.orthogonal_(b_cat, gain=init_scale)
    lora_B = b_cat.view(out_features, num_experts, rank).permute(1, 0, 2).contiguous()
    return lora_A, lora_B


def expert_delta(x, lora_A, lora_B, ids, scale, dropout, training):
    """Low-rank shift for ``x`` (``[rows, ..., in]``) under routing ``ids``."""
    dtype = x.dtype
    x_in = F.dropout(x, p=dropout, training=training) if dropout > 0 else x
    if isinstance(ids, int):
        a = F.linear(x_in, lora_A[ids].to(dtype))
        return scale * F.linear(a, lora_B[ids].to(dtype))
    ids = ids.to(device=x.device, dtype=torch.long).view(-1)
    if ids.numel() != x.size(0):
        raise RuntimeError(f"router has {ids.numel()} expert ids for a batch of {x.size(0)} rows")
    a_rows = lora_A.to(dtype)[ids]
    b_rows = lora_B.to(dtype)[ids]
    flat = x_in.reshape(x.size(0), -1, x.size(-1))
    a = torch.einsum("bti,bri->btr", flat, a_rows)
    delta = torch.einsum("btr,bor->bto", a, b_rows)
    return scale * delta.reshape(*x.shape[:-1], delta.size(-1))


def _make_hook(router):
    def hook(module, inputs, output):
        ids = router.ids
        if ids is None:
            return output
        delta = expert_delta(
            inputs[0], module.os_lora_A, module.os_lora_B, ids,
            router.scale, router.dropout, module.training,
        )
        return output + delta.to(output.dtype)
    return hook


def attach_block_experts(model, num_experts, rank, alpha, dropout=0.05, init_scale=0.02,
                         layers=DEFAULT_LAYERS, targets=DEFAULT_TARGETS, state=None):
    """Register K experts on the target modules and hook them.

    ``state`` is a sidecar blob (``load_sidecar``) whose tensors replace the
    random initialization.
    """
    core = unwrap_model(model)
    if getattr(core, "os_block_router", None) is not None:
        return core
    if state is not None:
        cfg = state["config"]
        num_experts, rank, alpha = cfg["num_experts"], cfg["rank"], cfg["alpha"]
        dropout = cfg.get("dropout", dropout)
        names = list(state["modules"].keys())
        layer_list = cfg.get("layers")
    else:
        layer_list = resolve_layers(layers, len(_blocks(core)))
        names = target_names(core, layer_list, targets)

    router = ExpertRouter(num_experts, rank, alpha, dropout)
    ref = next(core.parameters())
    for name in names:
        module = _get_module(core, name)
        in_f, out_f, _ = _conv_shape(module)
        if state is not None:
            lora_A = state["modules"][name]["A"].float()
            lora_B = state["modules"][name]["B"].float()
        else:
            lora_A, lora_B = init_expert_factors(num_experts, rank, in_f, out_f, init_scale)
        module.register_parameter("os_lora_A", nn.Parameter(lora_A.to(device=ref.device, dtype=ref.dtype)))
        module.register_parameter("os_lora_B", nn.Parameter(lora_B.to(device=ref.device, dtype=ref.dtype)))
        module._os_block_handle = module.register_forward_hook(_make_hook(router))

    core.os_block_router = router
    core.os_block_names = names
    core.os_block_config = {
        "num_experts": int(num_experts),
        "rank": int(rank),
        "alpha": float(alpha),
        "dropout": float(dropout),
        "init_scale": float(init_scale),
        "layers": layer_list,
        "targets": str(targets),
    }
    return core


def lora_modules(model):
    core = unwrap_model(model)
    return [(name, _get_module(core, name)) for name in getattr(core, "os_block_names", [])]


def lora_parameter_count(model):
    return sum(m.os_lora_A.numel() + m.os_lora_B.numel() for _, m in lora_modules(model))


@contextmanager
def route(model, ids):
    """Run the model with expert routing ``ids`` (None, int or LongTensor)."""
    core = unwrap_model(model)
    router = getattr(core, "os_block_router", None)
    if router is None:
        yield core
        return
    previous = router.ids
    router.ids = ids
    try:
        yield core
    finally:
        router.ids = previous


def stacked_ids(num_experts, batch, device):
    """Expert ids for a batch repeated K times, expert-major: [0]*B + [1]*B + ..."""
    return torch.arange(num_experts, device=device).repeat_interleave(batch)


def repeat_batch(batch, times):
    return {key: value.repeat(times, *([1] * (value.dim() - 1))) for key, value in batch.items()}


@contextmanager
def detached_lora_params(model):
    """Temporarily remove the LoRA tensors so ``save_pretrained`` writes a plain GPT-2."""
    core = unwrap_model(model)
    held = []
    for _, module in lora_modules(core):
        held.append((module, module._parameters.pop("os_lora_A"), module._parameters.pop("os_lora_B")))
    try:
        yield core
    finally:
        for module, lora_A, lora_B in held:
            module.register_parameter("os_lora_A", lora_A)
            module.register_parameter("os_lora_B", lora_B)


def save_sidecar(model, save_dir):
    core = unwrap_model(model)
    if getattr(core, "os_block_router", None) is None:
        return None
    os.makedirs(save_dir, exist_ok=True)
    blob = {
        "config": dict(core.os_block_config),
        "modules": {
            name: {
                "A": module.os_lora_A.detach().float().cpu(),
                "B": module.os_lora_B.detach().float().cpu(),
            }
            for name, module in lora_modules(core)
        },
    }
    path = os.path.join(save_dir, SIDECAR_NAME)
    torch.save(blob, path)
    return path


def load_sidecar(model_dir):
    path = os.path.join(model_dir, SIDECAR_NAME)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found (not a phase-1 OS-VDKL block checkpoint)")
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def ortho_penalty(model):
    """Mean over modules of ``sum_{i<j} ||normalize(B_i)^T normalize(B_j)||_F^2``."""
    mods = lora_modules(model)
    total = None
    for _, module in mods:
        lora_B = module.os_lora_B
        if lora_B.size(0) < 2:
            value = lora_B.float().sum() * 0.0
        else:
            normalized = F.normalize(lora_B.float(), p=2, dim=1)
            gram = torch.einsum("idr,jds->ijrs", normalized, normalized)
            pairs = torch.triu_indices(lora_B.size(0), lora_B.size(0), offset=1, device=lora_B.device)
            value = (gram[pairs[0], pairs[1]] ** 2).sum()
        total = value if total is None else total + value
    return total / max(1, len(mods))


# ---------------------------------------------------------------- merging


def task_vectors(state):
    """Dense Conv1D-layout task vectors ``tau[name][k] = s * A_k^T B_k^T`` (``[in, out]``)."""
    cfg = state["config"]
    scale = float(cfg["alpha"]) / float(cfg["rank"])
    out = {}
    for name, tensors in state["modules"].items():
        lora_A = tensors["A"].double()
        lora_B = tensors["B"].double()
        out[name] = torch.stack(
            [scale * lora_A[k].transpose(0, 1) @ lora_B[k].transpose(0, 1) for k in range(lora_A.size(0))]
        )
    return out


def ties_merge(vectors, density=0.2, lam=1.0):
    """TIES merging (Yadav et al., 2023) of ``vectors`` (``[K, ...]``).

    1. Trim: keep the top ``density`` fraction of entries by magnitude per expert.
    2. Elect: per entry, the sign of the summed trimmed values.
    3. Disjoint mean: average only the entries that agree with the elected sign.
    Returns ``lam * merged``.
    """
    num = vectors.size(0)
    flat = vectors.reshape(num, -1)
    if density < 1.0:
        keep = max(1, int(round(density * flat.size(1))))
        thresh = flat.abs().kthvalue(flat.size(1) - keep + 1, dim=1, keepdim=True).values
        trimmed = torch.where(flat.abs() >= thresh, flat, torch.zeros_like(flat))
    else:
        trimmed = flat
    sign = torch.sign(trimmed.sum(dim=0, keepdim=True))
    agree = (torch.sign(trimmed) == sign) & (trimmed != 0)
    summed = torch.where(agree, trimmed, torch.zeros_like(trimmed)).sum(dim=0)
    count = agree.sum(dim=0).clamp_min(1)
    merged = summed / count
    return (lam * merged).reshape(vectors.shape[1:])


def fold_into_model(model, deltas):
    """Add Conv1D-layout ``deltas[name]`` (``[in, out]``) to the base weights in place."""
    core = unwrap_model(model)
    with torch.no_grad():
        for name, delta in deltas.items():
            module = _get_module(core, name)
            _, _, is_conv = _conv_shape(module)
            update = delta if is_conv else delta.transpose(0, 1)
            module.weight.add_(update.to(device=module.weight.device, dtype=module.weight.dtype))
    return core
