"""Losses for the two-phase OS-VDKL block pipeline.

Phase 1 (``--type [adaptive-]os-block``), K experts inside the last blocks:

    L = L_global + lambda_local * L_local + mu * R_ortho

* ``L_global`` = FKL(p_T || Q_bar) with the log-mixture
  ``Q_bar = mean_k softmax(z_k / tau)`` over the full vocabulary.
  The teacher is not tempered (T = 1), as in WASD; only the student logits are
  divided by ``--student-temp``.
* ``L_local`` = top-M RKL of each expert toward its Sinkhorn-assigned share of
  the teacher. It is computed on a second pass whose base weights are detached
  (``torch.func.functional_call``), so it updates only the LoRA experts.
* ``R_ortho`` keeps the experts' B subspaces apart.

Phase 2 (``--type [adaptive-]os-p2``), a plain GPT-2 student:

    L = FKL(p_T || q_S) + beta(t) * RKL(q_S || p_E)

with ``p_E`` a frozen expert from phase 1.

This file does not import DeepSpeed, so the tests can load it directly.
"""

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint

from os_vdkl.block_lora import ortho_penalty, repeat_batch, route, stacked_ids, unwrap_model

_METRICS = {}


def last_block_metrics():
    return dict(_METRICS)


def _dist_mean(value):
    tensor = value.detach().float().reshape(())
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor = tensor / dist.get_world_size()
    return tensor


def _store(metrics):
    global _METRICS
    _METRICS = {key: float(_dist_mean(value).item()) for key, value in metrics.items()}


def log_domain_sinkhorn(cost, log_target, eps, iters):
    """Row-stochastic plan on an ``[N, M, K]`` cost with column mass ``1/K`` (same as distillm.losses)."""
    if log_target.dim() == 2:
        log_target = log_target.unsqueeze(-1)
    phi = -cost / eps
    log_k = math.log(cost.size(-1))
    for _ in range(int(iters)):
        phi = phi - torch.logsumexp(phi, dim=2, keepdim=True)
        phi = phi - torch.logsumexp(phi + log_target, dim=1, keepdim=True) - log_k
    return torch.softmax(phi, dim=2)


def block_token_losses(h_exp, h_loc, teacher_logits, head, temp, teacher_temp, top_m, sink_eps, sink_iters, eta_sem):
    """Sums over one chunk of active tokens.

    ``h_exp``: ``[n, K, d]`` final hidden states per expert (full graph).
    ``h_loc``: ``[n, K, d]`` the same states from the detached-base pass (graph
    only into LoRA), or ``None`` to skip ``L_local``.
    """
    head = head.float()
    teacher = teacher_logits.detach().float()
    num_experts = h_exp.size(1)
    vocab = teacher.size(-1)
    tau = temp if temp > 0 else 1.0
    t_tau = teacher_temp if teacher_temp > 0 else 1.0

    teacher_probs = torch.softmax(teacher / t_tau, dim=-1)
    logits = torch.einsum("nkd,vd->nkv", h_exp.float(), head)
    log_expert = torch.log_softmax(logits / tau, dim=-1)
    log_mixture = torch.logsumexp(log_expert, dim=1) - math.log(num_experts)
    global_sum = -(teacher_probs * log_mixture).sum()

    with torch.no_grad():
        ent_expert = -(log_expert.exp() * log_expert).sum(dim=-1)
        ent_mixture = -(log_mixture.exp() * log_mixture).sum(dim=-1)
        gain_sum = (ent_mixture - ent_expert.mean(dim=-1)).sum()

    if h_loc is None:
        zero = global_sum.new_zeros(())
        return global_sum, zero, gain_sum, zero

    support = max(1, min(int(top_m), vocab))
    top_vals, top_idx = torch.topk(teacher_probs, k=support, dim=-1)
    teacher_hat = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    head_support = head.detach()[top_idx]
    local_logits = torch.einsum("nmd,nkd->nmk", head_support, h_loc.float())
    log_local = torch.log_softmax(local_logits / tau, dim=1)
    local_probs = log_local.exp()

    with torch.no_grad():
        cost = -log_local
        if eta_sem > 0:
            head_norm = F.normalize(head_support, p=2, dim=-1)
            prototype = F.normalize(torch.einsum("nmk,nmd->nkd", local_probs, head_norm), p=2, dim=-1)
            cost = cost + eta_sem * (1.0 - torch.einsum("nmd,nkd->nmk", head_norm, prototype))
        gamma = log_domain_sinkhorn(cost, torch.log(teacher_hat.clamp_min(1e-12)), sink_eps, sink_iters)
        joint = gamma * teacher_hat.unsqueeze(-1)
        local_target = joint / joint.sum(dim=1, keepdim=True).clamp_min(1e-12)
        if num_experts < 2:
            tv_sum = local_probs.new_zeros(())
        else:
            acc = local_probs.new_zeros(())
            pairs = 0
            for i in range(num_experts):
                for j in range(i + 1, num_experts):
                    acc = acc + (0.5 * (local_probs[..., i] - local_probs[..., j]).abs().sum(dim=-1)).sum()
                    pairs += 1
            tv_sum = acc / pairs

    local_sum = (local_probs * (log_local - torch.log(local_target.clamp_min(1e-12)))).sum()
    return global_sum, local_sum, gain_sum, tv_sum


def _expert_hidden(core, batch, num_experts, detach_base=False):
    """Final hidden states ``[K, B, L, d]`` for every expert on ``batch``."""
    batch_size = batch["input_ids"].size(0)
    rep = repeat_batch(batch, num_experts)
    ids = stacked_ids(num_experts, batch_size, batch["input_ids"].device)
    transformer = core.transformer
    with route(core, ids):
        if detach_base:
            params = {
                name: (p if "os_lora_" in name else p.detach())
                for name, p in transformer.named_parameters()
            }
            out = functional_call(transformer, params, args=(), kwargs=dict(rep, use_cache=False))
        else:
            out = transformer(**rep, use_cache=False)
    hidden = out.last_hidden_state
    return hidden.view(num_experts, batch_size, *hidden.shape[1:])


def os_block_train_loss(args, model, teacher_model, model_batch, no_model_batch):
    core = unwrap_model(model)
    num_experts = core.os_block_router.num_experts
    with torch.no_grad():
        teacher_model.eval()
        teacher_logits = teacher_model(**model_batch, use_cache=False).logits

    lambda_local = float(args.os_lambda_local)
    hidden = _expert_hidden(core, model_batch, num_experts)
    hidden_loc = _expert_hidden(core, model_batch, num_experts, detach_base=True) if lambda_local > 0 else None

    labels = no_model_batch["label"]
    length = min(hidden.size(2), teacher_logits.size(1), labels.size(1))
    mask = labels[:, :length] != -100
    h_exp = hidden[:, :, :length][:, mask].transpose(0, 1)
    h_loc = hidden_loc[:, :, :length][:, mask].transpose(0, 1) if hidden_loc is not None else None
    teacher = teacher_logits[:, :length][mask]
    head = core.lm_head.weight
    num_tokens = h_exp.size(0)

    zero = h_exp.float().sum() * 0.0
    sums = [zero, zero, zero, zero]
    if num_tokens > 0:
        chunk = max(1, int(getattr(args, "os_chunk_tokens", 32)))
        use_ckpt = torch.is_grad_enabled()
        temp = float(getattr(args, "student_temp", 1.0))
        t_temp = float(getattr(args, "os_teacher_temp", 1.0))

        def _run(he, hl, te, w):
            return block_token_losses(
                he, hl, te, w, temp, t_temp, args.os_top_m,
                args.os_sinkhorn_eps, args.os_sinkhorn_iters, args.os_eta_sem,
            )

        for start in range(0, num_tokens, chunk):
            end = min(num_tokens, start + chunk)
            he = h_exp[start:end]
            hl = h_loc[start:end] if h_loc is not None else None
            te = teacher[start:end]
            if use_ckpt and end - start < num_tokens:
                parts = checkpoint(_run, he, hl, te, head, use_reentrant=False)
            else:
                parts = _run(he, hl, te, head)
            sums = [a + b for a, b in zip(sums, parts)]

    denom = max(1, num_tokens)
    l_global = sums[0] / denom
    l_local = sums[1] / (denom * num_experts)
    r_ortho = ortho_penalty(core)
    loss = l_global + lambda_local * l_local + float(args.os_mu_ortho) * r_ortho
    _store({
        "l_global": l_global,
        "l_local": l_local,
        "r_ortho": r_ortho,
        "entropy_gain": sums[2] / denom,
        "mean_tv": sums[3] / denom,
    })
    return loss


def os_block_mixture_nll(model, batch, labels, chunk_tokens=64):
    """Token-mean NLL of the uniform expert mixture (T = 1) on ``labels``."""
    core = unwrap_model(model)
    num_experts = core.os_block_router.num_experts
    hidden = _expert_hidden(core, batch, num_experts)
    length = min(hidden.size(2), labels.size(1))
    mask = labels[:, :length] != -100
    h = hidden[:, :, :length][:, mask].transpose(0, 1)
    target = labels[:, :length][mask]
    head = core.lm_head.weight
    if h.size(0) == 0:
        return h.float().sum() * 0.0

    def _nll(hc, tc, w):
        logits = torch.einsum("nkd,vd->nkv", hc.float(), w.float())
        log_p = torch.log_softmax(logits, dim=-1)
        picked = log_p.gather(-1, tc.view(-1, 1, 1).expand(-1, log_p.size(1), 1)).squeeze(-1)
        return -(torch.logsumexp(picked, dim=1) - math.log(log_p.size(1))).sum()

    total = h.float().sum() * 0.0
    use_ckpt = torch.is_grad_enabled()
    for start in range(0, h.size(0), chunk_tokens):
        end = min(h.size(0), start + chunk_tokens)
        if use_ckpt and end - start < h.size(0):
            total = total + checkpoint(_nll, h[start:end], target[start:end], head, use_reentrant=False)
        else:
            total = total + _nll(h[start:end], target[start:end], head)
    return total / h.size(0)


def expert_rkl_beta(args, global_step):
    beta = float(getattr(args, "expert_rkl_coef", 0.0))
    if getattr(args, "expert_rkl_schedule", "constant") == "linear" and args.total_iters:
        progress = min(1.0, max(0.0, (global_step - 1) / float(args.total_iters)))
        beta = beta * (1.0 - progress)
    return beta


def fkl_rkl_expert_loss(args, logits, teacher_logits, expert_logits, no_model_batch, global_step):
    """FKL(p_T || q_S) + beta(t) * RKL(q_S || p_E) on the active tokens.

    ``q_S`` uses ``--student-temp`` (as WASD); the teacher is untempered and
    the expert uses ``--expert-temp``.
    """
    labels = no_model_batch["label"]
    length = min(logits.size(1), teacher_logits.size(1), expert_logits.size(1), labels.size(1))
    mask = labels[:, :length] != -100
    student = logits[:, :length][mask].float()
    teacher = teacher_logits[:, :length][mask].float()
    expert = expert_logits[:, :length][mask].float()
    num_tokens = max(1, student.size(0))

    tau = float(getattr(args, "student_temp", 1.0)) or 1.0
    e_tau = float(getattr(args, "expert_temp", 1.0)) or 1.0
    log_q = torch.log_softmax(student / tau, dim=-1)
    q = log_q.exp()
    p_t = torch.softmax(teacher, dim=-1)
    log_p_e = torch.log_softmax(expert / e_tau, dim=-1)

    inf_s = torch.isinf(student)
    fkl = -torch.masked_fill(p_t * log_q, inf_s | torch.isinf(teacher), 0.0).sum() / num_tokens
    rkl_terms = torch.masked_fill(q * (log_q - log_p_e), inf_s | torch.isinf(expert), 0.0)
    rkl = rkl_terms.sum() / num_tokens

    beta = expert_rkl_beta(args, global_step)
    loss = fkl + beta * rkl
    _store({"fkl_teacher": fkl, "rkl_expert": rkl, "beta": torch.tensor(beta, device=fkl.device)})
    return loss
