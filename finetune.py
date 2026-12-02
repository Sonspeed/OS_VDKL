import time
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from torch.optim import AdamW
import deepspeed

import random
import json
from tqdm import tqdm
import math
import datetime

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoConfig,
    GenerationConfig)

from transformers import get_constant_schedule_with_warmup, get_polynomial_decay_schedule_with_warmup
from torch.optim.lr_scheduler import CosineAnnealingLR

from arguments import get_args

from data_utils.lm_datasets import LMTrainDataset
from utils import get_optimizer_params, get_optimizer_params_peft, print_args, initialize
from utils import print_rank, get_rank
from utils import save_rank
from utils import all_gather
from utils import load_parallel, save_parallel
from utils import get_tokenizer, get_model

from distillm import forward_kl, reverse_kl, js_distance, tv_distance, ab_div, AKL, alphanet, bdkd
from distillm import skewed_forward_kl, skewed_reverse_kl
from distillm import SampleGenerator, ReplayBuffer
from distillm import last_os_vdkl_metrics
from os_vdkl.multi_lora import save_os_multi_lora, unwrap_model
from os_vdkl import block_lora
from os_vdkl.block_losses import (
    fkl_rkl_expert_loss,
    last_block_metrics,
    os_block_mixture_nll,
    os_block_train_loss,
)
from os_vdkl import resume as resume_utils

from rouge_metric import compute_metrics

from peft import PeftModel

torch.set_num_threads(4)


def format_duration(seconds):
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "unknown"
    seconds = int(round(seconds))
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    chunks = []
    if days:
        chunks.append(f"{days}d")
    if days or hours:
        chunks.append(f"{hours}h")
    if days or hours or minutes:
        chunks.append(f"{minutes}m")
    chunks.append(f"{secs}s")
    return "".join(chunks)


def build_time_estimate(args, dataset, global_step, step_time_sum, step_time_count):
    """Wall-time estimate from measured optimizer steps and validation passes."""
    if step_time_count <= 0:
        return None
    avg_step = step_time_sum / step_time_count
    remaining = max(int(args.total_iters) - int(global_step), 0)
    epochs = int(args.estimate_epochs) if getattr(args, "estimate_epochs", None) else int(args.epochs)
    steps_per_epoch = int(args.train_iters_per_epoch)
    full_steps = steps_per_epoch * epochs
    eval_times = list(getattr(args, "eval_time_history", []) or [])
    measured_eval = float(np.mean(eval_times)) if eval_times else 0.0
    measured_dev = len(dataset["dev"]) if dataset is not None and "dev" in dataset else 0
    target_dev = int(args.estimate_dev_num) if getattr(args, "estimate_dev_num", None) else measured_dev
    eval_scale = (float(target_dev) / float(measured_dev)) if measured_dev else 1.0
    n_evals = epochs + 1
    eval_seconds = measured_eval * eval_scale * n_evals
    train_seconds = full_steps * avg_step
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {
        "gpu": gpu_name,
        "gpu_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "batch_size": int(args.batch_size),
        "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
        "avg_step_seconds": avg_step,
        "measured_steps": int(step_time_count),
        "warmup_steps_excluded": 1,
        "this_run_total_steps": int(args.total_iters),
        "this_run_remaining_steps": remaining,
        "this_run_eta_seconds": remaining * avg_step,
        "this_run_eta": format_duration(remaining * avg_step),
        "steps_per_epoch": steps_per_epoch,
        "full_epochs": epochs,
        "full_steps": full_steps,
        "full_train_seconds": train_seconds,
        "full_train": format_duration(train_seconds),
        "measured_eval_seconds": measured_eval,
        "measured_dev_examples": int(measured_dev),
        "scaled_dev_examples": int(target_dev),
        "full_eval_count": n_evals,
        "full_eval_seconds": eval_seconds,
        "full_eval": format_duration(eval_seconds),
        "full_eta_seconds": train_seconds + eval_seconds,
        "full_eta": format_duration(train_seconds + eval_seconds),
        "init_threshold": getattr(args, "init_threshold", None),
        "notes": (
            "Step time is the mean optimizer step after the first warmup step, "
            "with the launcher's initial adaptive threshold. Those steps distill "
            "the Dolly tokens and run the language-model forward. If the adaptive "
            "threshold later triggers student sampling, those steps also generate "
            "max_length - max_prompt_length tokens. Validation time is scaled from "
            "the measured dev subset to scaled_dev_examples, counting the initial "
            "validation plus one validation per epoch. The language-model batch uses "
            "the same sequence length as a pretraining row."
        ),
    }


def write_time_estimate(args, estimate):
    if estimate is None or not getattr(args, "save", None):
        return
    if dist.is_initialized() and dist.get_rank() != 0:
        return
    path = os.path.join(args.save, "time_estimate.json")
    with open(path, "w") as f:
        json.dump(estimate, f, indent=2)
        f.write("\n")
    line = (
        f"time estimate | gpu {estimate['gpu']} x{estimate['gpu_count']} | "
        f"batch {estimate['batch_size']} | {estimate['avg_step_seconds']:.2f}s/step | "
        f"this run eta {estimate['this_run_eta']} | "
        f"full {estimate['full_epochs']} epochs ({estimate['full_steps']} steps, "
        f"{estimate['steps_per_epoch']}/epoch) train {estimate['full_train']} + "
        f"eval {estimate['full_eval']} = {estimate['full_eta']}"
    )
    print_rank(line)
    save_rank(line, os.path.join(args.save, "log.txt"))
    args.latest_time_estimate = estimate


def save_student_checkpoint(args, tokenizer, model, save_dir):
    if dist.is_initialized() and dist.get_rank() != 0:
        return
    os.makedirs(save_dir, exist_ok=True)
    print_rank(f"Model save to {save_dir}")
    tokenizer.save_pretrained(save_dir)
    core = model.module if hasattr(model, "module") else model
    if getattr(core, "os_block_router", None) is not None:
        # Block experts live in os_block_lora.pt; the HF files are the plain backbone.
        with block_lora.detached_lora_params(core):
            core.save_pretrained(save_dir, safe_serialization=False)
        block_lora.save_sidecar(core, save_dir)
        return
    # Branch adapters live in os_multi_lora.pt. Keep them out of the HF
    # state dict so AutoModelForCausalLM can load the distilled student.
    held = {}
    for name in ("os_lora_A", "os_lora_B"):
        if name in getattr(core, "_parameters", {}):
            held[name] = core._parameters.pop(name)
    try:
        core.save_pretrained(save_dir, safe_serialization=False)
    finally:
        for name, param in held.items():
            core.register_parameter(name, param)
    save_os_multi_lora(core, save_dir, args)


def get_teacher_model(args, device):
    config = AutoConfig.from_pretrained(args.teacher_model_path)
    if args.model_parallel:
        raise NotImplementedError
    else:
        config.is_model_parallel = False
        try:
            model = AutoModelForCausalLM.from_pretrained(args.teacher_model_path, config=config, device_map={"": device}, torch_dtype=torch.float16)
        except:
            model = AutoModelForCausalLM.from_pretrained(args.teacher_model_path, config=config, device_map={"": device}, torch_dtype=torch.float32)
            model = model.half()

        if args.peft is not None and args.teacher_peft_path is not None:
            if args.peft == "lora":
                model = PeftModel.from_pretrained(model, args.teacher_peft_path)
                model = model.merge_and_unload()
            else:
                raise NotImplementedError
        else:
            if dist.get_rank() == 0:
                print(' > number of parameters: {}'.format(sum([p.nelement() for p in model.parameters()])), flush=True)

    model.eval()

    return model


def get_expert_model(args, device):
    """Frozen phase-1 expert (a plain GPT-2 checkpoint) used as the phase-2 RKL target."""
    if os.path.exists(os.path.join(args.expert_model_path, block_lora.SIDECAR_NAME)) or \
            os.path.exists(os.path.join(args.expert_model_path, "os_multi_lora.pt")):
        raise ValueError(
            f"{args.expert_model_path} still has LoRA sidecars; pass a merged expert from tools/os_block_merge.py"
        )
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.expert_model_path, device_map={"": device}, torch_dtype=dtype)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    if dist.get_rank() == 0:
        print(f" > expert model {args.expert_model_path} | {sum(p.numel() for p in model.parameters())} params", flush=True)
    return model


def get_optimizer(args, model):
    """Set up the optimizer."""

    # Build parameter groups (weight decay and non-decay).
    while isinstance(model, DDP):
        model = model.module

    if args.peft is not None:
        param_groups = get_optimizer_params_peft(args, model)
    else:
        param_groups = get_optimizer_params(args, model)

    # Use AdamW.
    optimizer = AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    print_rank(f'Optimizer = {optimizer.__class__.__name__}')
    return optimizer


def get_learning_rate_scheduler(args, optimizer):
    if args.total_iters is None:
        args.total_iters = args.train_iters_per_epoch * args.epochs
    if args.lr_decay_style == "constant":
        lr_scheduler = get_constant_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup_iters)
    elif args.lr_decay_style == "cosine":
        lr_scheduler = CosineAnnealingLR(optimizer, T_max=args.total_iters, eta_min=args.lr_min)
    elif args.lr_decay_style == "noam":
        lr_scheduler = get_polynomial_decay_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup_iters, num_training_steps=args.total_iters, power=0.5)
    else:
        raise ValueError(f"lr_scheduler of type {args.lr_decay_style} is not supported yet.")

    return lr_scheduler


def setup_model_and_optimizer(args, ds_config, device, set_optim=True):
    # get the model
    model = get_model(args, device)
    # get the optimizer and lr_scheduler
    if set_optim:
        optimizer = get_optimizer(args, model)
        lr_scheduler = get_learning_rate_scheduler(args, optimizer)
    else:
        optimizer, lr_scheduler = None, None

    model, optimizer, _, lr_scheduler = deepspeed.initialize(model=model, optimizer=optimizer, args=args, lr_scheduler=lr_scheduler, mpu=None, config_params=ds_config)

    # get the memory usage
    print_rank("Model mem\n", torch.cuda.memory_summary())
    return model, optimizer, lr_scheduler


def prepare_dataset(args, tokenizer):
    data = {}
    rng_sample = random.Random(args.seed)
    if args.do_train:
        data["train"] = LMTrainDataset(args, tokenizer, args.data_dir, "train", args.train_num, args.train_ratio, rng_sample)
        print_rank("train num", len(data["train"]))
        data["dev"] = LMTrainDataset(args, tokenizer, args.data_dir, "valid", args.dev_num, args.dev_ratio, rng_sample)
    elif args.do_eval:
        data["test"] = LMTrainDataset(args, tokenizer, args.data_dir, "valid", args.dev_num, args.dev_ratio, rng_sample)
    else:
        raise ValueError("Do train and do eval must set one")

    # pre-trained dataset
    if args.do_train and args.lm_data_dir is not None:
        data["pt_train"] = LMTrainDataset(args, tokenizer, args.lm_data_dir, "train", args.train_num, args.train_ratio, rng_sample)
        print_rank("train num", len(data["pt_train"]))
    return data


def pt_loss(args, model, model_batch, no_model_batch):
    if getattr(args, "os_block", False):
        # Pretraining CE on the uniform expert mixture, the same distribution as L_global.
        return os_block_mixture_nll(model, model_batch, no_model_batch["label"])
    core = unwrap_model(model) if getattr(args, "os_vdkl", False) else None
    previous_mode = getattr(core, "os_decode_mode", None) if core is not None else None
    if core is not None and hasattr(core, "os_decode_mode"):
        # Pretraining CE is on the coupled mixture, the same predictive distribution as L_global.
        core.os_decode_mode = "mixture"
        core.os_branch_ids = None
        core.os_force_branch = None
    try:
        outputs = model(**model_batch, return_dict=True, use_cache=False)
        logits = outputs.logits
        loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
        lm_loss = loss_fn(logits.view(-1, logits.size(-1)), no_model_batch["label"].view(-1))
        return lm_loss
    finally:
        if core is not None and previous_mode is not None:
            core.os_decode_mode = previous_mode


def symmetrize_and_selfloop(coo: torch.sparse_coo_tensor, self_val: float = 1.0):
    coo = coo.coalesce()
    idx = coo.indices()
    v = coo.values()
    L = coo.size(0)

    i_idx, j_idx = idx[0], idx[1]
    sym_i = torch.cat([i_idx, j_idx], dim=0)
    sym_j = torch.cat([j_idx, i_idx], dim=0)
    sym_v = torch.cat([v, v], dim=0)

    self_idx = torch.arange(L, device=v.device)
    self_v = torch.full((L,), self_val, device=v.device)

    all_i = torch.cat([sym_i, self_idx], dim=0)
    all_j = torch.cat([sym_j, self_idx], dim=0)
    all_v = torch.cat([sym_v, self_v], dim=0)

    coords = torch.stack([all_i, all_j], dim=1)
    unique_coords, inv = torch.unique(coords, dim=0, return_inverse=True)
    max_v = torch.zeros(unique_coords.size(0), device=v.device)
    max_v = max_v.scatter_reduce(0, inv, all_v, reduce='amax', include_self=True)

    return torch.sparse_coo_tensor(unique_coords.t(), max_v, (L, L), device=v.device)


def get_token_embeddings(args, model, teacher_model):
    if args.wd_cost_emb == "teacher":
        if 'openllama' in args.ckpt_name:
            embeddings = teacher_model.model.embed_tokens.weight
        elif 'gpt2' in args.ckpt_name:
            embeddings = teacher_model.transformer.wte.weight
        else:
            raise NotImplementedError(f"Unknown model family for --wd-cost-emb: {args.ckpt_name}")
    elif args.wd_cost_emb == "student":
        if 'openllama' in args.ckpt_name:
            embeddings = model.module.base_model.model.model.embed_tokens.weight
        elif 'gpt2' in args.ckpt_name:
            embeddings = model.transformer.wte.weight
        else:
            raise NotImplementedError(f"Unknown model family for --wd-cost-emb: {args.ckpt_name}")
    else:
        raise NotImplementedError(f"Unknown --wd-cost-emb: {args.wd_cost_emb}")
    return embeddings.data.detach().float()


def build_sparse_cost(args, embeddings):
    N = embeddings.shape[0]
    k = args.wd_cost_dim
    block_size = args.wd_block_size

    if args.wd_cost_type == 'cos':
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1, eps=1e-8)

    rows, cols, vals = [], [], []
    for start in tqdm(range(0, N, block_size), desc="Building sparse cost matrix", disable=(get_rank() != 0)):
        end = min(start + block_size, N)
        block = embeddings[start:end]
        if args.wd_cost_type == 'L2':
            dists = torch.cdist(block, embeddings, p=2)
        elif args.wd_cost_type == 'cos':
            dists = 1 - block @ embeddings.T
        else:
            raise NotImplementedError(f"Unknown --wd-cost-type: {args.wd_cost_type}")
        distances, indices = torch.topk(dists, k + 1, largest=False)
        distances = distances[:, 1:]  # drop self
        indices = indices[:, 1:]
        rows.append(torch.arange(start, end, device=embeddings.device).repeat_interleave(k))
        cols.append(indices.reshape(-1))
        vals.append(distances.reshape(-1))

    indices = torch.stack([torch.cat(rows), torch.cat(cols)], dim=0).long()
    costs = torch.cat(vals).float()
    return indices.cpu(), costs.cpu()


def get_sparse_cost_kernel(args, model, teacher_model, device):
    emb_model_name = args.teacher_ckpt_name if args.wd_cost_emb == "teacher" else args.ckpt_name
    cost_dir = os.path.join(args.base_path, args.wd_cost_dir)
    tag = f"{emb_model_name}_{args.wd_cost_emb}_{args.wd_cost_type}_k{args.wd_cost_dim}"
    cost_save_path = os.path.join(cost_dir, f"cost_{tag}.pt")
    indices_save_path = os.path.join(cost_dir, f"indices_{tag}.pt")

    if not os.path.exists(cost_save_path):
        if get_rank() == 0:
            embeddings = get_token_embeddings(args, model, teacher_model)
            indices, costs = build_sparse_cost(args, embeddings)
            os.makedirs(cost_dir, exist_ok=True)
            torch.save(costs, cost_save_path)
            torch.save(indices, indices_save_path)
        if dist.is_initialized():
            dist.barrier()
    print_rank(f"Loading sparse cost matrix from {cost_save_path}")

    costs = torch.load(cost_save_path).to(device)
    indices = torch.load(indices_save_path).to(device)
    N = teacher_model.config.vocab_size

    K_vals = torch.exp(-costs / args.wd_epsilon)
    mat_K = torch.sparse_coo_tensor(indices, K_vals, size=(N, N))
    mat_K = symmetrize_and_selfloop(mat_K).coalesce()
    mat_Kt = mat_K.transpose(0, 1).coalesce()
    return mat_K, mat_Kt


def get_distil_loss(args, tokenizer, model, teacher_model, model_batch, no_model_batch, logits, epoch, mat_K=None, mat_Kt=None, outputs=None,
                    expert_model=None, global_step=1):
    if isinstance(args.type, str) and "os-p2" in args.type:
        if expert_model is None:
            raise ValueError("--type os-p2 needs --expert-model-path")
        with torch.no_grad():
            teacher_model.eval()
            teacher_logits = teacher_model(**model_batch, use_cache=False).logits
            expert_logits = expert_model(**model_batch, use_cache=False).logits
        return fkl_rkl_expert_loss(args, logits, teacher_logits, expert_logits, no_model_batch, global_step)
    with torch.no_grad():
        teacher_model.eval()
        teacher_outputs = teacher_model(**model_batch, use_cache=False)
        teacher_logits = teacher_outputs.logits
    if args.model_parallel:
        raise NotImplementedError
    else:
        if getattr(args, "os_vdkl", False) or (isinstance(args.type, str) and "os-vdkl" in args.type):
            from distillm.losses import os_vdkl_loss
            return os_vdkl_loss(args, outputs if outputs is not None else logits, teacher_logits, no_model_batch, model)
        if "sfkl" in args.type:
            distil_loss = skewed_forward_kl(logits, teacher_logits, no_model_batch, lam=args.skew_alpha)
        elif "srkl" in args.type:
            distil_loss = skewed_reverse_kl(logits, teacher_logits, no_model_batch, lam=args.skew_alpha)
        elif "jsd" in args.type:
            distil_loss = js_distance(logits, teacher_logits, no_model_batch)
        elif "tvd" in args.type:
            distil_loss = tv_distance(logits, teacher_logits, no_model_batch)
        elif "fkl" in args.type or args.type == "kd":
            distil_loss = forward_kl(logits, teacher_logits, no_model_batch)
        elif "rkl" in args.type:
            distil_loss = reverse_kl(logits, teacher_logits, no_model_batch)
        elif "ab" in args.type:
            distil_loss = ab_div(logits, teacher_logits, no_model_batch, args.ab_alpha, args.ab_beta)
        elif "bdkd" in args.type:
            distil_loss = bdkd(logits, teacher_logits, no_model_batch)
        elif "alphanet" in args.type:
            distil_loss = alphanet(logits, teacher_logits, no_model_batch, args.ab_alpha, args.ab_beta)
        elif "akl" in args.type:
            distil_loss = AKL(logits, teacher_logits, no_model_batch)
        elif "amid" in args.type:
            from distillm import amid
            distil_loss = amid(logits, teacher_logits, no_model_batch, args, epoch=epoch, mat_K=mat_K, mat_Kt=mat_Kt, student_temp=args.student_temp)

        else:
            raise ValueError(f"Distillation type {args.type} is not supported yet.")
    return distil_loss


def get_teacher_lm_loss(args, tokenizer, model, teacher_model, model_batch):
    with torch.no_grad():
        t_gen_out = teacher_model.generate(**model_batch, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, max_length=args.max_length,
                                           top_k=0, top_p=1, temperature=1.0, do_sample=True, return_dict_in_generate=True, output_scores=False)

    full_ids = t_gen_out.sequences

    input_ids = full_ids[:, :-1]
    mask = (input_ids != tokenizer.pad_token_id).long()
    labels = full_ids[:, 1:]
    labels = torch.masked_fill(labels, mask == 0, -100)
    labels[:, :model_batch["input_ids"].size(1) - 1] = -100
    loss_mask = (labels != -100).float()

    new_batch = {"input_ids": input_ids, "attention_mask": mask}

    if args.model_type in ["gpt2"]:
        position_ids = torch.cumsum(mask, dim=-1) - 1
        position_ids = torch.masked_fill(position_ids, mask == 0, 0)
        new_batch["position_ids"] = position_ids

    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    outputs = model(**new_batch, return_dict=True, use_cache=False)
    logits = outputs.logits
    lm_loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))

    return lm_loss


def finetune(args, tokenizer: AutoTokenizer, model: deepspeed.DeepSpeedEngine, optimizer: AdamW, lr_scheduler, dataset, device, teacher_model=None, expert_model=None):
    print_rank("Start Fine-tuning")

    # print_inspect(model, '*')
    if args.model_parallel:
        raise NotImplementedError
    else:
        dp_world_size = dist.get_world_size()
        dp_rank = dist.get_rank()
        dp_group = None
        loss_func = nn.CrossEntropyLoss()

    sampler = DistributedSampler(dataset["train"], shuffle=True, drop_last=True, rank=dp_rank, num_replicas=dp_world_size)
    train_dataloader = DataLoader(dataset['train'], sampler=sampler, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=dataset["train"].collate)

    if "pt_train" in dataset:
        pt_sampler = DistributedSampler(dataset["pt_train"], shuffle=True, drop_last=True, rank=dp_rank, num_replicas=dp_world_size)
        pt_train_dataloader = DataLoader(dataset['pt_train'], sampler=pt_sampler, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=dataset["pt_train"].collate)
        pt_train_iter = iter(pt_train_dataloader)

    student_generator = SampleGenerator(args, tokenizer)

    step, global_step = 1, 1
    total_loss, total_distil_loss, total_time = 0.0, 0.0, 0.0

    adaptive_threshold = args.init_threshold if "adaptive" in args.type else None
    replay_buffer = ReplayBuffer(args)
    start_epoch = 0
    resumed = resume_utils.load_epoch_state(args, model, replay_buffer) if getattr(args, "resume", False) else None
    if resumed is not None:
        step = int(resumed["step"])
        global_step = int(resumed["global_step"])
        adaptive_threshold = resumed.get("adaptive_threshold", adaptive_threshold)
        prev_avg_loss = float(resumed["prev_avg_loss"])
        args.eval_time_history = list(resumed.get("eval_time_history", []) or [])
        start_epoch = int(resumed["epochs_done"])
        print_rank(
            f"resume | {start_epoch} epochs done | global step {global_step} | "
            f"threshold {adaptive_threshold} | replay buffer {len(replay_buffer)}"
        )
        save_rank(f"resume | {start_epoch} epochs done | global step {global_step}", os.path.join(args.save, "log.txt"))
        if "pt_train" in dataset:
            pt_sampler.set_epoch(start_epoch)
            pt_train_iter = iter(pt_train_dataloader)
    else:
        # prev_avg_loss, _ = evaluate(args, tokenizer, model, dataset["dev"], "dev", 0, device, adaptive_threshold)
        prev_avg_loss = evaluate(args, tokenizer, model, dataset["dev"], "dev", 0, device, adaptive_threshold, step_tag=0)
    uses_block_metrics = getattr(args, "os_block", False) or (isinstance(args.type, str) and "os-p2" in args.type)

    total_res = []
    os_metric_sums = {}
    os_metric_steps = 0
    metric_suffix = ""
    step_time_sum = 0.0
    step_time_count = 0
    opt_time = 0.0
    progress_lines = dp_rank == 0 and os.environ.get("OS_VDKL_PROGRESS") == "1"
    train_bar = None
    full_epochs = int(args.estimate_epochs) if getattr(args, "estimate_epochs", None) else int(args.epochs)
    print_rank(
        f"time estimate | this run {args.total_iters} steps | "
        f"{args.train_iters_per_epoch} steps/epoch | "
        f"full schedule {full_epochs} epochs | "
        f"ETA starts after the warmup step"
    )
    if progress_lines:
        print(f"@@progress_total {int(args.total_iters)}", flush=True)
    elif dp_rank == 0 and (sys.stderr.isatty() or getattr(args, "tqdm", False)):
        train_bar = tqdm(
            total=int(args.total_iters), initial=min(int(args.total_iters), global_step - 1),
            desc="train", unit="step", dynamic_ncols=True, file=sys.stderr,
            mininterval=1.0 if sys.stderr.isatty() else 10.0,
        )

    if args.amid_div_name in ['wass', 'sink'] and not getattr(args, "os_vdkl", False) \
            and not getattr(args, "os_block", False) and "os-p2" not in args.type:
        mat_K, mat_Kt = get_sparse_cost_kernel(args, model, teacher_model, device)
    else:
        mat_K, mat_Kt = None, None

    for epoch in range(start_epoch, args.epochs):
        if global_step > args.total_iters:
            break
        sampler.set_epoch(epoch)
        if train_bar is not None:
            train_bar.set_description(f"train ep {epoch + 1}/{args.epochs}")

        model.train()
        for it, (model_batch, no_model_batch, gen_data) in enumerate(train_dataloader):
            dataset["train"].move_to_device(model_batch, no_model_batch, gen_data, device)

            if args.lm_data_dir is not None:
                try:
                    pt_model_batch, pt_no_model_batch, pt_gen_data = next(pt_train_iter)
                    # pt_model_batch, pt_no_model_batch, pt_gen_data = pt_train_iter.next()
                except:
                    pt_train_iter = iter(pt_train_dataloader)
                    # pt_model_batch, pt_no_model_batch, pt_gen_data = pt_train_iter.next()
                    pt_model_batch, pt_no_model_batch, pt_gen_data = next(pt_train_iter)

                dataset["pt_train"].move_to_device(pt_model_batch, pt_no_model_batch, pt_gen_data, device)

            torch.cuda.synchronize()
            st_time = time.time()
            if args.teacher_model_path is not None:
                # # sampling ratio:
                if "adaptive" in args.type:
                    samp_threshold = adaptive_threshold * (1 - global_step / args.total_iters)
                if "adaptive" in args.type:
                    if args.replay_ratio == "constant":
                        samp_threshold = adaptive_threshold * 0.5
                    elif args.replay_ratio == "increasing":
                        samp_threshold = adaptive_threshold * global_step / args.total_iters
                    else:
                        samp_threshold = adaptive_threshold * (1 - global_step / args.total_iters)

                # data generation
                if args.student_gen:
                    r = np.random.uniform(0, 1)
                    if "mixed" in args.type and r < args.mixed_alpha:
                        model_batch = student_generator.run_sample(model, gen_data)
                        no_model_batch["label"] = model_batch.pop("no_model_batch")

                        replay_buffer.move_to_memory(model_batch, no_model_batch)
                        model_batch, no_model_batch = replay_buffer.sample()
                        model_batch, no_model_batch = replay_buffer.move_to_device(model_batch, no_model_batch, device)

                    elif "adaptive" in args.type and (r < samp_threshold or (r < adaptive_threshold and len(replay_buffer) < args.capacity)):

                        model_batch = student_generator.run_sample(model, gen_data)
                        no_model_batch["label"] = model_batch.pop("no_model_batch")

                        if args.model_type in ["opt"]:
                            model_batch.pop('position_ids')

                        replay_buffer.move_to_memory(model_batch, no_model_batch)

                    elif "adaptive" in args.type and r < adaptive_threshold:
                        model_batch, no_model_batch = replay_buffer.sample()
                        model_batch, no_model_batch = replay_buffer.move_to_device(model_batch, no_model_batch, device)

                    model.train()

            if getattr(args, "os_block", False):
                if teacher_model is None:
                    raise ValueError("--os-block training needs --teacher-model-path")
                # K-fold expert forward + detached-base local pass; no plain forward needed.
                distil_loss = os_block_train_loss(args, model, teacher_model, model_batch, no_model_batch)
                if args.kd_ratio is not None and args.kd_ratio < 1:
                    lm_loss = os_block_mixture_nll(model, model_batch, no_model_batch["label"])
                    loss = (1 - args.kd_ratio) * lm_loss + args.kd_ratio * distil_loss
                else:
                    loss = distil_loss
            else:
                if getattr(args, "os_vdkl", False):
                    os_core = unwrap_model(model)
                    if hasattr(os_core, "os_decode_mode"):
                        # kd_ratio == 1 drops the token CE, so skip the mixture logits on this forward.
                        os_core.os_decode_mode = "mixture" if args.kd_ratio is not None and args.kd_ratio < 1 else "base"
                        os_core.os_branch_ids = None
                        os_core.os_force_branch = None

                outputs = model(**model_batch, use_cache=False)

                logits = outputs.logits
                if args.model_parallel:
                    raise NotImplementedError
                else:
                    lm_loss = loss_func(logits.float().view(-1, logits.shape[-1]), no_model_batch["label"].view(-1))

                if teacher_model is not None:
                    distil_loss = get_distil_loss(args, tokenizer, model, teacher_model, model_batch, no_model_batch, logits, epoch,
                                                  mat_K=mat_K, mat_Kt=mat_Kt, outputs=outputs,
                                                  expert_model=expert_model, global_step=global_step)
                    loss = (1 - args.kd_ratio) * lm_loss + args.kd_ratio * distil_loss
                else:
                    loss = lm_loss

            if args.lm_data_dir is not None:
                assert args.lm_coef is not None
                loss += args.lm_coef * pt_loss(args, model, pt_model_batch, pt_no_model_batch)

            model.backward(loss)
            model.step()

            dist.all_reduce(loss, dist.ReduceOp.SUM, group=dp_group)
            global_loss = loss.item() / dp_world_size

            global_distil_loss = 0
            if teacher_model is not None:
                dist.all_reduce(distil_loss, dist.ReduceOp.SUM, group=dp_group)
                global_distil_loss = distil_loss.item() / dp_world_size
                total_distil_loss += global_distil_loss

            torch.cuda.synchronize()
            elapsed_time = time.time() - st_time

            total_loss += global_loss
            total_time += elapsed_time
            opt_time += elapsed_time
            if global_step > 1:
                step_time_sum += elapsed_time
                step_time_count += 1

            # Logging
            if (getattr(args, "os_vdkl", False) or uses_block_metrics) and teacher_model is not None:
                os_metrics = last_block_metrics() if uses_block_metrics else last_os_vdkl_metrics()
                if os_metrics:
                    os_metric_steps += 1
                    for key, value in os_metrics.items():
                        os_metric_sums[key] = os_metric_sums.get(key, 0.0) + value
                    metric_suffix = " | " + " ".join(f"{key}: {value:.4f}" for key, value in os_metrics.items())
                else:
                    metric_suffix = ""
            else:
                metric_suffix = ""

            def get_log(log_loss, log_distil_loss, log_time):
                return ("train | epoch {:3d} | Iter: {:6d}/{:6d} | global iter: {:6d}/{:6d} | loss: {:.4f} | ds_loss: {:.4f} | lr: {:.4e} | scale: {:10.4f} | micro time: {:.3f} | step time: {:.3f}".format(
                    epoch,
                    step,
                    args.total_iters * args.gradient_accumulation_steps,
                    global_step,
                    args.total_iters,
                    log_loss,
                    log_distil_loss,
                    lr_scheduler.get_last_lr()[0],
                    optimizer.cur_scale if hasattr(optimizer, "cur_scale") else 0,
                    elapsed_time,
                    log_time,
                ) + metric_suffix)

            if args.mid_log_num > 0:
                mid_log_step = args.gradient_accumulation_steps // args.mid_log_num
                mid_log_step = 1 if mid_log_step == 0 else mid_log_step
                if step % mid_log_step == 0:
                    print_rank(get_log(global_loss, global_distil_loss, 0))

            if global_step % args.log_interval == 0 and step % args.gradient_accumulation_steps == 0:
                if os_metric_steps > 0:
                    averaged = {key: value / os_metric_steps for key, value in os_metric_sums.items()}
                    metric_suffix = " | " + " ".join(f"{key}: {value:.4f}" for key, value in averaged.items())
                    try:
                        import wandb
                        if getattr(wandb, "run", None) is not None:
                            wandb.log({f"os_vdkl/{key}": value for key, value in averaged.items()}, step=global_step)
                    except Exception:
                        pass
                estimate = build_time_estimate(args, dataset, global_step, step_time_sum, step_time_count)
                if estimate is not None:
                    metric_suffix += (
                        f" | eta {estimate['this_run_eta']} | "
                        f"full {estimate['full_epochs']}ep {estimate['full_eta']}"
                    )
                    write_time_estimate(args, estimate)
                log_str = get_log(total_loss / (args.log_interval * args.gradient_accumulation_steps), total_distil_loss / (args.log_interval * args.gradient_accumulation_steps), total_time / (args.log_interval))
                print_rank("*" * 100)
                print_rank(log_str)
                print_rank(args.save)
                print_rank("*" * 100)
                save_rank(log_str, os.path.join(args.save, "log.txt"))
                total_loss, total_distil_loss, total_time = 0.0, 0.0, 0.0
                os_metric_sums = {}
                os_metric_steps = 0
                metric_suffix = ""

            # Checkpointing
            if args.save and args.save_interval and global_step % args.save_interval == 0 and step % args.gradient_accumulation_steps == 0:
                save_dir_path = os.path.join(args.save, str(global_step))
                if args.model_parallel:
                    raise NotImplementedError
                save_student_checkpoint(args, tokenizer, model, save_dir_path)
                dist.barrier()

            # Evaluation
            if args.eval_interval and global_step % args.eval_interval == 0 and step % args.gradient_accumulation_steps == 0:
                # curr_avg_loss, cur_res = evaluate(args, tokenizer, model, dataset["dev"], "dev", epoch, device, adaptive_threshold)
                curr_avg_loss = evaluate(args, tokenizer, model, dataset["dev"], "dev", epoch, device, adaptive_threshold, step_tag=global_step)
                if "adaptive" in args.type:
                    if curr_avg_loss >= prev_avg_loss + args.loss_eps:
                        adaptive_threshold += 0.1
                        adaptive_threshold = min(adaptive_threshold, 1.0)
                        prev_avg_loss = curr_avg_loss
                # total_res.append([step]+cur_res)
                model.train()

            step += 1
            if step % args.gradient_accumulation_steps == 0:
                global_step += 1
                done = global_step - 1
                if progress_lines:
                    lr_now = lr_scheduler.get_last_lr()[0]
                    print(
                        f"@@progress {done} {int(args.total_iters)} {global_loss:.4f} {global_distil_loss:.4f} {lr_now:.4e} {opt_time:.3f}",
                        flush=True,
                    )
                elif train_bar is not None:
                    train_bar.update(1)
                    train_bar.set_postfix(
                        loss=f"{global_loss:.4f}",
                        ds=f"{global_distil_loss:.4f}",
                        lr=f"{lr_scheduler.get_last_lr()[0]:.2e}",
                        sec=f"{opt_time:.1f}",
                    )
                opt_time = 0.0

            if global_step > args.total_iters:
                break
        else:
            # The epoch finished: commit a resume point (model, optimizer, scheduler, RNG, replay buffer).
            if getattr(args, "resume", False) and args.save:
                resume_utils.save_epoch_state(args, model, epoch + 1, {
                    "step": step,
                    "global_step": global_step,
                    "adaptive_threshold": adaptive_threshold,
                    "prev_avg_loss": float(prev_avg_loss),
                    "eval_time_history": list(getattr(args, "eval_time_history", []) or []),
                }, replay_buffer)
                print_rank(f"resume point saved after epoch {epoch + 1} (global step {global_step})")
            continue
        break

    if train_bar is not None:
        train_bar.close()

    if args.save:
        final_dir = os.path.join(args.save, "final")
        if args.model_parallel:
            raise NotImplementedError
        save_student_checkpoint(args, tokenizer, model, final_dir)
        if dist.get_rank() == 0:
            estimate = build_time_estimate(
                args, dataset, min(global_step, args.total_iters), step_time_sum, step_time_count,
            )
            if estimate is not None:
                with open(os.path.join(final_dir, "time_estimate.json"), "w") as handle:
                    json.dump(estimate, handle, indent=2)
                    handle.write("\n")
                write_time_estimate(args, estimate)
        dist.barrier()
        if getattr(args, "hf_repo", None) and os.environ.get("OS_VDKL_NO_PUSH") != "1":
            if dist.get_rank() == 0:
                from os_vdkl.publish import push_checkpoint
                push_checkpoint(final_dir, args.hf_repo, private=bool(getattr(args, "hf_private", False)))
            dist.barrier()

    return model


def _record_val_score(args, step_tag, res):
    """Keep one validation ROUGE-L per checkpoint step (re-runs after a resume overwrite)."""
    path = os.path.join(args.save, "val_scores.json")
    scores = {}
    if os.path.exists(path):
        with open(path) as handle:
            scores = json.load(handle)
    scores[str(int(step_tag))] = res
    tmp = path + ".tmp"
    with open(tmp, "w") as handle:
        json.dump(scores, handle, indent=1, sort_keys=True)
    os.replace(tmp, path)


def evaluate(args, tokenizer, model, dataset: LMTrainDataset, split, epoch, device, adaptive_threshold=None, step_tag=None):
    eval_t0 = time.time()
    collate_fn = dataset.collate

    if args.model_parallel:
        raise NotImplementedError
    else:
        dp_world_size = dist.get_world_size()
        dp_rank = dist.get_rank()
        dp_group = None
        loss_func = nn.CrossEntropyLoss()

    print_rank("dp size", dp_world_size)

    if getattr(args, "os_vdkl", False):
        os_core = unwrap_model(model)
        if hasattr(os_core, "os_decode_mode"):
            os_core.os_decode_mode = "mixture"
            os_core.os_branch_ids = None
            os_core.os_force_branch = None

    # Phase-1 block experts: the loss is the mixture NLL, and every expert is decoded.
    block_router = getattr(unwrap_model(model), "os_block_router", None) if getattr(args, "os_block", False) else None
    gen_routes = list(range(block_router.num_experts)) if block_router is not None else [None]

    generation_config = GenerationConfig(
        do_sample=args.do_sample,
        top_p=args.top_p,
        top_k=args.top_k,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
        min_length=None,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
        return_dict_in_generate=True,
        output_scores=False
    )

    sampler = DistributedSampler(dataset, shuffle=False, drop_last=False, rank=dp_rank, num_replicas=dp_world_size)
    dataloader = DataLoader(dataset, sampler=sampler, batch_size=args.eval_batch_size, num_workers=args.num_workers, collate_fn=collate_fn)

    model.eval()
    all_loss = 0.0
    step = 0

    all_response_ids = {r: [] for r in gen_routes}

    with torch.no_grad():
        for it, (model_batch, no_model_batch, gen_data) in enumerate(tqdm(dataloader, desc="Evaluating", disable=(dist.get_rank() != 0))):
            dataset.move_to_device(model_batch, no_model_batch, gen_data, device)
            if block_router is not None:
                loss = os_block_mixture_nll(model, model_batch, no_model_batch["label"])
            else:
                logits = model(**model_batch).logits
                if args.model_parallel:
                    raise NotImplementedError
                else:
                    loss = loss_func(logits.view(-1, logits.shape[-1]), no_model_batch["label"].view(-1))

            max_new_tokens = args.max_length - gen_data["input_ids"].size(1)

            if args.eval_gen:
                for route_id in gen_routes:
                    if route_id is None:
                        gen_out = model.generate(**gen_data, generation_config=generation_config, max_new_tokens=max_new_tokens)
                    else:
                        with block_lora.route(model, route_id):
                            gen_out = model.generate(**gen_data, generation_config=generation_config, max_new_tokens=max_new_tokens)

                    full_ids = gen_out.sequences

                    full_ids = F.pad(full_ids, (0, args.max_length - full_ids.shape[1]), value=tokenizer.pad_token_id)

                    response_ids = full_ids[:, gen_data["input_ids"].size(1):]
                    all_response_ids[route_id].append(response_ids)

            dist.all_reduce(loss, dist.ReduceOp.SUM, group=dp_group)
            loss = loss / dp_world_size
            all_loss += loss.item()
            step += 1

    responses_by_route = {}
    if args.eval_gen:
        for route_id in gen_routes:
            ids = torch.cat(all_response_ids[route_id], dim=0)
            ids = all_gather(ids, dim=1, world_size=dp_world_size, group=dp_group, op="stack")
            ids = ids.view(-1, ids.size(-1))
            responses_by_route[route_id] = tokenizer.batch_decode(ids, skip_special_tokens=True)

    if get_rank() == 0:
        avg_loss = all_loss / step
        if args.eval_gen:
            references = dataset.answers
            eval_dir = os.path.join(args.save, "eval", str(epoch if step_tag is None else step_tag))
            print_rank(eval_dir)
            os.makedirs(eval_dir, exist_ok=True)
            results = {}
            for route_id in gen_routes:
                responses = responses_by_route[route_id][:len(references)]
                results[route_id] = compute_metrics(responses, references)
                name = "answers.jsonl" if route_id is None else f"answers_expert{route_id}.jsonl"
                with open(os.path.join(eval_dir, name), "w") as f:
                    for resp in responses:
                        f.write(json.dumps({"text": resp}) + "\n")
            if block_router is not None:
                for route_id in gen_routes:
                    expert_line = f"{split}_expert{route_id} | {results[route_id]}"
                    print_rank(expert_line)
                    save_rank(expert_line, os.path.join(args.save, "log.txt"))
                best = max(gen_routes, key=lambda r: results[r]["rougeL"])
                res = dict(results[best])
                res["best_expert"] = best
                res["experts_rougeL"] = [results[r]["rougeL"] for r in gen_routes]
            else:
                res = results[None]
            if split == "dev" and step_tag is not None:
                _record_val_score(args, step_tag, dict(res, avg_loss=avg_loss))
        else:
            res = {}

        if "adaptive" in args.type:
            log_str = f"{split} | avg_loss: {avg_loss} | {res} | threshold: {adaptive_threshold}"
        else:
            log_str = f"{split} | avg_loss: {avg_loss} | {res}"
        print_rank(log_str)
        save_rank(log_str, os.path.join(args.save, "log.txt"))

    eval_seconds = time.time() - eval_t0
    history = getattr(args, "eval_time_history", None)
    if history is None:
        args.eval_time_history = []
    args.eval_time_history.append(eval_seconds)
    print_rank(f"eval wall time: {format_duration(eval_seconds)} ({eval_seconds:.1f}s) over {step} batches, {len(dataset)} examples")

    return all_loss / step # , [avg_loss, res["exact_match"], res["rougeL"]]


def main():
    torch.backends.cudnn.enabled = False

    args = get_args()
    initialize(args)

    if dist.get_rank() == 0:
        print_args(args)
        with open(os.path.join(args.save, "args.json"), "w") as f:
            json.dump(vars(args), f)

    device = torch.cuda.current_device()
    cur_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    save_rank("\n\n" + "=" * 30 + f" EXP at {cur_time} " + "=" * 30, os.path.join(args.save, "log.txt"))

    with open(args.deepspeed_config, "r") as f:
        ds_config = json.load(f)

    ds_config["gradient_accumulation_steps"] = args.gradient_accumulation_steps
    ds_config["train_micro_batch_size_per_gpu"] = args.batch_size
    ds_config["gradient_clipping"] = args.clip_grad
    ds_config["steps_per_print"] = 10000000

    if not args.do_train:
        ds_config["zero_optimization"]["stage"] = 0

    ### args.fp32 = not ds_config["fp16"]["enabled"]
    args.fp32 = False

    args.deepspeed_config = None

    # get the tokenizer
    tokenizer = get_tokenizer(args)
    dataset = prepare_dataset(args, tokenizer)

    dp_world_size = dist.get_world_size()

    if args.do_train:
        args.train_iters_per_epoch = int(len(dataset["train"]) / (args.batch_size * dp_world_size * args.gradient_accumulation_steps))
        print_rank("Train iters per epoch", args.train_iters_per_epoch)
        if args.total_iters is None:
            args.total_iters = args.train_iters_per_epoch * args.epochs
        if args.epochs is None:
            args.epochs = math.ceil(args.total_iters / args.train_iters_per_epoch)
        print_rank("total_iters", args.total_iters)

        if args.save_interval == -1:
            args.save_interval = args.train_iters_per_epoch

        if args.eval_interval == -1:
            args.eval_interval = args.train_iters_per_epoch

    model, optimizer, lr_scheduler = setup_model_and_optimizer(args, ds_config, device, set_optim=args.do_train)

    if args.teacher_model_type is None:
        args.teacher_model_type = args.model_type

    if args.teacher_model_path is not None:
        teacher_model = get_teacher_model(args, device)
    else:
        teacher_model = None

    expert_model = get_expert_model(args, device) if getattr(args, "expert_model_path", None) else None

    if args.do_train:
        model = finetune(args, tokenizer, model, optimizer, lr_scheduler, dataset, device,
                         teacher_model=teacher_model, expert_model=expert_model)

    if args.do_eval:
        evaluate(args, tokenizer, model, dataset["test"], "test", 0, device)


if __name__ == "__main__":
    main()
