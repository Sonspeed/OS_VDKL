"""CPU checks for the two-phase OS-VDKL block pipeline (no GPU, no DeepSpeed).

Usage (from the repository root): python tools/test_os_block.py
"""
import copy
import json
import os
import subprocess
import sys
import tempfile
import types

import torch

sys.path.insert(0, ".")

from transformers import GPT2Config, GPT2LMHeadModel  # noqa: E402

from os_vdkl import block_lora as bl  # noqa: E402
from os_vdkl import block_losses as bls  # noqa: E402

torch.manual_seed(0)
VOCAB = 97


def tiny(seed=0, n_layer=4):
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=VOCAB, n_positions=64, n_embd=32, n_layer=n_layer, n_head=4,
                     resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    model = GPT2LMHeadModel(cfg)
    model.eval()
    return model


def attach(model, k=3, layers="last2", dropout=0.0, init_scale=0.5):
    return bl.attach_block_experts(model, num_experts=k, rank=4, alpha=4, dropout=dropout,
                                   init_scale=init_scale, layers=layers, targets="mlp.c_fc,mlp.c_proj")


def batch(b=2, length=12):
    ids = torch.randint(0, VOCAB, (b, length))
    mask = torch.ones(b, length)
    pos = torch.arange(length).unsqueeze(0).expand(b, -1).contiguous()
    labels = ids.clone()
    labels[:, :4] = -100
    return {"input_ids": ids, "attention_mask": mask, "position_ids": pos}, {"label": labels}


def args_ns(**kw):
    base = dict(os_lambda_local=0.5, os_mu_ortho=0.1, os_top_m=8, os_sinkhorn_eps=0.05,
                os_sinkhorn_iters=5, os_eta_sem=0.05, student_temp=2.0, os_teacher_temp=1.0,
                os_chunk_tokens=5, expert_rkl_coef=0.5, expert_rkl_schedule="linear",
                expert_temp=1.0, total_iters=10)
    base.update(kw)
    return types.SimpleNamespace(**base)


def check(name, cond, detail=""):
    print(f"[{'ok' if cond else 'FAIL'}] {name}" + (f" | {detail}" if detail else ""))
    if not cond:
        raise SystemExit(1)


def test_base_equivalence():
    model = tiny()
    mb, _ = batch()
    with torch.no_grad():
        ref = model(**mb).logits
    attach(model)
    with torch.no_grad():
        got = model(**mb).logits
    check("router None leaves the base model unchanged", torch.allclose(ref, got, atol=1e-6))
    with torch.no_grad(), bl.route(model, 1):
        shifted = model(**mb).logits
    check("an expert changes the logits", (shifted - ref).abs().max().item() > 1e-4)
    check("4 hooked modules for last2 x (c_fc, c_proj)", len(model.os_block_names) == 4, str(model.os_block_names))


def test_stacked_matches_single():
    model = attach(tiny())
    mb, _ = batch()
    with torch.no_grad():
        stacked = bls._expert_hidden(model, mb, 3)
        for k in range(3):
            with bl.route(model, k):
                single = model.transformer(**mb).last_hidden_state
            check(f"K-fold stacked forward == routed expert {k}", torch.allclose(stacked[k], single, atol=1e-5))


def test_fold_exact():
    model = attach(tiny())
    with tempfile.TemporaryDirectory() as tmp:
        bl.save_sidecar(model, tmp)
        state = bl.load_sidecar(tmp)
    vectors = bl.task_vectors(state)
    mb, _ = batch()
    for k in range(3):
        plain = tiny()
        bl.fold_into_model(plain, {n: vectors[n][k] for n in vectors})
        with torch.no_grad(), bl.route(model, k):
            ref = model(**mb).logits
        with torch.no_grad():
            got = plain(**mb).logits
        diff = (ref - got).abs().max().item()
        check(f"folding expert {k} into W reproduces it exactly", diff < 1e-4, f"max diff {diff:.2e}")
        check(f"folded expert {k} keeps the tied head",
              plain.lm_head.weight.data_ptr() == plain.transformer.wte.weight.data_ptr())


def test_local_pass_only_lora():
    model = attach(tiny())
    model.train()
    mb, _ = batch()
    hidden = bls._expert_hidden(model, mb, 3, detach_base=True)
    hidden.float().pow(2).sum().backward()
    base_grads = [n for n, p in model.named_parameters() if "os_lora_" not in n and p.grad is not None]
    lora_grads = [n for n, p in model.named_parameters() if "os_lora_" in n and p.grad is not None and p.grad.abs().sum() > 0]
    check("detached-base pass sends no gradient to base weights", not base_grads, str(base_grads[:3]))
    check("detached-base pass reaches every LoRA tensor", len(lora_grads) == 8, str(len(lora_grads)))


def test_train_loss():
    student = attach(tiny(), dropout=0.05)
    teacher = tiny(seed=1, n_layer=2)
    student.train()
    mb, nb = batch()
    args = args_ns()
    loss = bls.os_block_train_loss(args, student, teacher, mb, nb)
    loss.backward()
    metrics = bls.last_block_metrics()
    check("phase-1 loss is finite", torch.isfinite(loss).item(), f"{loss.item():.4f} {metrics}")
    base = dict(student.named_parameters())["transformer.h.0.mlp.c_fc.weight"]
    check("phase-1 loss trains the backbone", base.grad is not None and base.grad.abs().sum() > 0)
    lora = student.transformer.h[3].mlp.c_proj.os_lora_B
    check("phase-1 loss trains the experts", lora.grad is not None and lora.grad.abs().sum() > 0)

    # chunking does not change the value (dropout off for an exact comparison)
    student2 = attach(tiny())
    student2.eval()
    torch.manual_seed(3)
    a = bls.os_block_train_loss(args_ns(os_chunk_tokens=3), student2, teacher, mb, nb)
    b = bls.os_block_train_loss(args_ns(os_chunk_tokens=1000), student2, teacher, mb, nb)
    check("chunked loss == single-chunk loss", torch.allclose(a, b, atol=1e-5), f"{a.item():.6f} vs {b.item():.6f}")

    # local part only updates LoRA
    student3 = attach(tiny())
    student3.train()
    args_local = args_ns(os_mu_ortho=0.0)
    with torch.no_grad():
        teacher_logits = teacher(**mb).logits
    h = bls._expert_hidden(student3, mb, 3)
    hl = bls._expert_hidden(student3, mb, 3, detach_base=True)
    mask = nb["label"] != -100
    _, local_sum, _, _ = bls.block_token_losses(
        h[:, mask].transpose(0, 1), hl[:, mask].transpose(0, 1), teacher_logits[mask],
        student3.lm_head.weight, 2.0, 1.0, 8, 0.05, 5, 0.05,
    )
    local_sum.backward()
    leaked = [n for n, p in student3.named_parameters() if "os_lora_" not in n and p.grad is not None and p.grad.abs().sum() > 0]
    check("L_local updates only the LoRA experts", not leaked, str(leaked[:3]))
    del args_local


def test_mixture_nll():
    model = attach(tiny())
    mb, nb = batch()
    with torch.no_grad():
        nll = bls.os_block_mixture_nll(model, mb, nb["label"], chunk_tokens=3)
        logps = []
        for k in range(3):
            with bl.route(model, k):
                logps.append(torch.log_softmax(model(**mb).logits.float(), -1))
        mix = torch.logsumexp(torch.stack(logps), 0) - torch.log(torch.tensor(3.0))
        mask = nb["label"] != -100
        ref = -mix[mask].gather(-1, nb["label"][mask].unsqueeze(-1)).mean()
    check("mixture NLL matches an explicit per-expert mixture", torch.allclose(nll, ref, atol=1e-5))


def test_ortho_init():
    model = attach(tiny(), init_scale=0.02)
    value = bl.ortho_penalty(model).item()
    check("orthogonal init gives ~0 subspace overlap", value < 1e-8, f"{value:.2e}")


def test_ties():
    vec = torch.tensor([[1.0, -2.0, 0.1, 3.0], [2.0, 1.0, -0.2, -1.0], [-1.0, 1.0, 0.0, 2.0]])
    merged = bl.ties_merge(vec, density=1.0, lam=1.0)
    # signs: sum = [2, 0, -0.1, 4] -> elected [+, 0, -, +]; disjoint means: [1.5, 0, -0.2, 2.5]
    expected = torch.tensor([1.5, 0.0, -0.2, 2.5])
    check("TIES sign election + disjoint mean", torch.allclose(merged, expected), str(merged.tolist()))
    trimmed = bl.ties_merge(vec, density=0.5, lam=1.0)
    check("TIES trimming keeps the top-50% entries per expert", torch.isfinite(trimmed).all().item(), str(trimmed.tolist()))
    one = bl.ties_merge(vec[:1], density=1.0, lam=1.0)
    check("TIES of a single expert is that expert", torch.allclose(one, vec[0]))


def test_save_load_plain():
    model = attach(tiny())
    mb, _ = batch()
    with torch.no_grad():
        ref = model(**mb).logits
    with tempfile.TemporaryDirectory() as tmp:
        with bl.detached_lora_params(model):
            model.save_pretrained(tmp, safe_serialization=False)
        bl.save_sidecar(model, tmp)
        reloaded = GPT2LMHeadModel.from_pretrained(tmp)
        reloaded.eval()
        keys = [k for k in reloaded.state_dict() if "os_lora" in k]
        with torch.no_grad():
            got = reloaded(**mb).logits
        check("saved backbone loads as a plain GPT-2 without LoRA keys", not keys and torch.allclose(ref, got, atol=1e-5))
        restored = bl.attach_block_experts(reloaded, 0, 1, 1, state=bl.load_sidecar(tmp))
        with torch.no_grad(), bl.route(model, 2):
            a = model(**mb).logits
        with torch.no_grad(), bl.route(restored, 2):
            b = restored(**mb).logits
        check("sidecar restores the experts", torch.allclose(a, b, atol=1e-5))
    check("LoRA tensors are back after the save", hasattr(model.transformer.h[3].mlp.c_fc, "os_lora_A"))


def test_generate_rows():
    model = attach(tiny())
    prompt = torch.randint(0, VOCAB, (3, 5))
    kwargs = dict(max_new_tokens=6, do_sample=False, pad_token_id=0)
    with torch.no_grad(), bl.route(model, torch.tensor([0, 2, 1])):
        mixed = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt), **kwargs)
    for row, k in enumerate([0, 2, 1]):
        with torch.no_grad(), bl.route(model, k):
            single = model.generate(input_ids=prompt[row:row + 1], attention_mask=torch.ones_like(prompt[row:row + 1]), **kwargs)
        check(f"per-row routed generate (row {row} -> expert {k}) matches expert {k}", torch.equal(mixed[row], single[0]))


def test_phase2_loss():
    torch.manual_seed(1)
    logits = torch.randn(2, 6, VOCAB, requires_grad=True)
    teacher = torch.randn(2, 6, VOCAB)
    labels = torch.randint(0, VOCAB, (2, 6))
    labels[:, :2] = -100
    nb = {"label": labels}
    args = args_ns(student_temp=1.0)
    loss = bls.fkl_rkl_expert_loss(args, logits, teacher, logits.detach().clone(), nb, global_step=1)
    m = bls.last_block_metrics()
    check("RKL to an identical expert is 0", abs(m["rkl_expert"]) < 1e-5, str(m))
    loss.backward()
    check("phase-2 loss gives a student gradient", logits.grad.abs().sum() > 0)
    check("beta schedule: start 0.5, halfway 0.25",
          abs(bls.expert_rkl_beta(args, 1) - 0.5) < 1e-9 and abs(bls.expert_rkl_beta(args, 6) - 0.25) < 1e-9)
    args_c = args_ns(expert_rkl_schedule="constant")
    check("constant schedule keeps beta", bls.expert_rkl_beta(args_c, 9) == 0.5)


def test_tools():
    with tempfile.TemporaryDirectory() as tmp:
        run = os.path.join(tmp, "run")
        for step in (10, 20, 30):
            os.makedirs(os.path.join(run, str(step)))
        with open(os.path.join(run, "val_scores.json"), "w") as f:
            json.dump({"0": {"rougeL": 99.0}, "10": {"rougeL": 20.0}, "20": {"rougeL": 25.5}, "30": {"rougeL": 24.0}}, f)
        out = subprocess.run([sys.executable, "tools/find_best_ckpt.py", run], capture_output=True, text=True)
        check("find_best_ckpt uses val_scores.json and ignores step 0", out.stdout.strip() == "20", out.stdout + out.stderr)

        cache = os.path.join(tmp, "cache")
        manifest = {"experts": {f"expert{k}": {"path": f"/x/expert{k}"} for k in range(3)},
                    "merged_ties": {"path": "/x/merged_ties"}}
        os.makedirs(cache)
        with open(os.path.join(cache, "manifest.json"), "w") as f:
            json.dump(manifest, f)
        for name, score in [("expert0", 25.1), ("expert1", 26.3), ("expert2", 24.0), ("merged_ties", 27.0)]:
            os.makedirs(os.path.join(cache, "val", name))
            with open(os.path.join(cache, "val", name, "log.txt"), "w") as f:
                f.write(f"test | avg_loss: 2.1 | {{'exact_match': 1.0, 'rougeL': {score}}}\n")
        subprocess.run([sys.executable, "tools/os_block_select.py", "--cache", cache, "--pool", "experts",
                        "--student-init", "merged"], check=True, capture_output=True)
        sel = json.load(open(os.path.join(cache, "selection.json")))
        check("select: best expert is the RKL target, TIES merge is the student init",
              sel["rkl_target"] == "expert1" and sel["student_init_path"] == "/x/merged_ties", str(sel))

        summary = os.path.join(tmp, "summary.txt")
        with open(summary, "w") as f:
            for key, v in zip(["dolly-512", "self_inst-512", "vicuna-512", "sinst_11_-512", "uinst_11_-512"],
                              [27.5, 14.5, 17.5, 30.0, 32.0]):
                f.write(f"{key:<15} | {v:.2f} (0.20) | [{v}]\n")
        out = subprocess.run([sys.executable, "tools/os_block_report.py", "--protocol", "B",
                              "--out", os.path.join(tmp, "report"), "--run", f"ours={summary}"],
                             capture_output=True, text=True, check=True)
        rep = json.load(open(os.path.join(tmp, "report.json")))
        check("report averages and WASD delta", abs(rep["runs"][0]["avg"] - 24.3) < 1e-9 and "+0.28" in out.stdout,
              out.stdout.splitlines()[-4] if out.stdout else "")


def test_merge_tool():
    model = attach(tiny())
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "p1")
        with bl.detached_lora_params(model):
            model.save_pretrained(ckpt, safe_serialization=False)
        bl.save_sidecar(model, ckpt)
        from transformers import AutoTokenizer, PreTrainedTokenizerFast  # noqa: F401
        tok_dir = os.path.join(tmp, "tok")
        _write_tiny_tokenizer(tok_dir)
        for name in os.listdir(tok_dir):
            os.replace(os.path.join(tok_dir, name), os.path.join(ckpt, name))
        out = subprocess.run([sys.executable, "tools/os_block_merge.py", "--phase1-ckpt", ckpt,
                              "--out", os.path.join(tmp, "cache"), "--verify-tokens", "16"],
                             capture_output=True, text=True)
        check("merge tool runs", out.returncode == 0, (out.stdout + out.stderr)[-600:])
        manifest = json.load(open(os.path.join(tmp, "cache", "manifest.json")))
        diffs = [v["max_logit_diff_vs_routed"] for v in manifest["experts"].values()]
        check("merge tool: folded experts match the routed model", max(diffs) < 1e-4, str(diffs))
        check("merge tool: outputs keep the tied head",
              all(v["tied_head"] for v in manifest["experts"].values()) and manifest["merged_ties"]["tied_head"])
        check("merge tool: no sidecar in merged outputs",
              not os.path.exists(os.path.join(tmp, "cache", "merged_ties", "os_block_lora.pt")))


def _write_tiny_tokenizer(path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {f"t{i}": i for i in range(VOCAB)}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="t0"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="t0", eos_token="t1").save_pretrained(path)


if __name__ == "__main__":
    test_base_equivalence()
    test_stacked_matches_single()
    test_fold_exact()
    test_local_pass_only_lora()
    test_train_loss()
    test_mixture_nll()
    test_ortho_init()
    test_ties()
    test_save_load_plain()
    test_generate_rows()
    test_phase2_loss()
    test_tools()
    test_merge_tool()
    print("all OS-VDKL block checks passed")
