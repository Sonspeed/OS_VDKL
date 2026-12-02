"""Fold phase-1 block experts into plain GPT-2 checkpoints and cache them for phase 2.

Usage:
  python tools/os_block_merge.py --phase1-ckpt <phase1 run>/<best step> --out <cache dir> \
      [--ties-density 0.2] [--ties-lambda 1.0]

Writes to --out:
  expert<k>/      W + s * A_k^T B_k^T for every hooked module (exactly expert k)
  merged_ties/    W + TIES(tau_1..tau_K)   (trim -> elect sign -> disjoint mean, x lambda)
  manifest.json   source, LoRA config, TIES settings, sign-conflict stats, and the
                  max |logit| difference between each folded expert and the routed
                  phase-1 model (the fold is exact, so this should be ~1e-5 in fp32)

Every output is a standard GPT-2 (124M, tied head) with no LoRA sidecar, so
phase 2 loads it with AutoModelForCausalLM.
"""

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from os_vdkl.block_lora import (  # noqa: E402
    attach_block_experts,
    fold_into_model,
    load_sidecar,
    route,
    task_vectors,
    ties_merge,
)


def flat_ties(vectors, names, density, lam):
    """TIES over all modules at once: trimming keeps the top ``density`` of each expert's full task vector."""
    shapes = [vectors[n].shape[1:] for n in names]
    flat = torch.cat([vectors[n].reshape(vectors[n].size(0), -1).float() for n in names], dim=1)
    merged = ties_merge(flat, density=density, lam=lam).double()
    out, offset = {}, 0
    for name, shape in zip(names, shapes):
        size = int(torch.tensor(shape).prod().item())
        out[name] = merged[offset:offset + size].reshape(shape)
        offset += size
    signs = torch.sign(flat)
    conflict = ((signs > 0).any(0) & (signs < 0).any(0)).float().mean().item()
    return out, conflict


def load_plain(path, device):
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(device)
    model.eval()
    return model


def save_plain(model, tokenizer, path):
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path, safe_serialization=False)
    tokenizer.save_pretrained(path)
    assert not os.path.exists(os.path.join(path, "os_block_lora.pt"))


def tied(model):
    return model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase1-ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ties-density", type=float, default=0.2)
    parser.add_argument("--ties-lambda", type=float, default=1.0)
    parser.add_argument("--verify-tokens", type=int, default=64)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = load_sidecar(args.phase1_ckpt)
    cfg = state["config"]
    names = list(state["modules"].keys())
    num_experts = int(cfg["num_experts"])
    tokenizer = AutoTokenizer.from_pretrained(args.phase1_ckpt)
    vectors = task_vectors(state)

    routed = load_plain(args.phase1_ckpt, device)
    attach_block_experts(routed, num_experts, cfg["rank"], cfg["alpha"], state=state)
    routed.eval()
    torch.manual_seed(0)
    probe = torch.randint(0, routed.config.vocab_size, (2, args.verify_tokens), device=device)

    manifest = {
        "source": os.path.abspath(args.phase1_ckpt),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "lora": cfg,
        "modules": names,
        "ties": {"density": args.ties_density, "lambda": args.ties_lambda},
        "experts": {},
    }

    for k in range(num_experts):
        model = load_plain(args.phase1_ckpt, device)
        fold_into_model(model, {n: vectors[n][k] for n in names})
        with torch.no_grad(), route(routed, k):
            ref = routed(input_ids=probe).logits
        with torch.no_grad():
            got = model(input_ids=probe).logits
        diff = (ref - got).abs().max().item()
        path = os.path.join(args.out, f"expert{k}")
        save_plain(model, tokenizer, path)
        reloaded = load_plain(path, "cpu")
        manifest["experts"][f"expert{k}"] = {
            "path": os.path.abspath(path),
            "max_logit_diff_vs_routed": diff,
            "tied_head": tied(reloaded),
            "params": sum(p.numel() for p in reloaded.parameters()),
        }
        print(f"[merge] expert{k}: max |logit diff| vs routed phase-1 = {diff:.2e}", flush=True)
        if diff > 1e-2:
            sys.exit(f"[merge] expert{k} does not match the routed model (diff {diff}); refusing to cache it")
        del model, reloaded

    merged, conflict = flat_ties(vectors, names, args.ties_density, args.ties_lambda)
    model = load_plain(args.phase1_ckpt, device)
    fold_into_model(model, merged)
    path = os.path.join(args.out, "merged_ties")
    save_plain(model, tokenizer, path)
    reloaded = load_plain(path, "cpu")
    manifest["merged_ties"] = {
        "path": os.path.abspath(path),
        "sign_conflict_fraction_before_trim": conflict,
        "tied_head": tied(reloaded),
        "params": sum(p.numel() for p in reloaded.parameters()),
    }
    print(f"[merge] merged_ties: experts disagree in sign on {100 * conflict:.1f}% of entries (before trimming)", flush=True)

    with open(os.path.join(args.out, "manifest.json"), "w") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"[merge] wrote {args.out}/manifest.json", flush=True)


if __name__ == "__main__":
    main()
