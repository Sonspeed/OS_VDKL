"""Pick the phase-2 RKL target from the validation ROUGE-L of the cached candidates.

Usage:
  python tools/os_block_select.py --cache <cache dir> --pool experts --student-init merged \
      [--sft-init results/gpt2/train/init/gpt2-base]

Reads ``<cache>/val/<candidate>/log.txt`` (one ``test | avg_loss: ... | {... 'rougeL': x}``
line written by ``finetune.py --do-eval`` on the Dolly validation split) and writes
``<cache>/selection.json``:

  rkl_target        best candidate in the pool (``experts``: expert0..K-1;
                    ``all``: the experts and merged_ties)
  student_init      ``merged`` -> merged_ties (TIES of all experts), ``sft`` -> --sft-init
"""

import argparse
import json
import os
import re
import sys

ROUGE = re.compile(r"test\s*\|.*?['\"]rougeL['\"]\s*:\s*([0-9]+(?:\.[0-9]+)?)")


def read_score(log_path):
    score = None
    with open(log_path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = ROUGE.search(line)
            if match:
                score = float(match.group(1))
    return score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--pool", choices=["experts", "all"], default="experts")
    parser.add_argument("--student-init", choices=["merged", "sft"], default="merged")
    parser.add_argument("--sft-init", default=None)
    args = parser.parse_args()

    with open(os.path.join(args.cache, "manifest.json")) as handle:
        manifest = json.load(handle)
    candidates = {name: info["path"] for name, info in manifest["experts"].items()}
    candidates["merged_ties"] = manifest["merged_ties"]["path"]

    scores = {}
    for name in candidates:
        log_path = os.path.join(args.cache, "val", name, "log.txt")
        if not os.path.exists(log_path):
            sys.exit(f"[select] missing validation log for {name}: {log_path}")
        score = read_score(log_path)
        if score is None:
            sys.exit(f"[select] no rougeL line in {log_path}")
        scores[name] = score

    pool = [n for n in scores if n.startswith("expert")] if args.pool == "experts" else list(scores)
    target = max(pool, key=lambda n: scores[n])
    if args.student_init == "merged":
        init_path = candidates["merged_ties"]
    else:
        if not args.sft_init:
            sys.exit("[select] --student-init sft needs --sft-init")
        init_path = os.path.abspath(args.sft_init)

    selection = {
        "val_rougeL": scores,
        "pool": args.pool,
        "rkl_target": target,
        "rkl_target_path": candidates[target],
        "student_init": args.student_init,
        "student_init_path": init_path,
    }
    with open(os.path.join(args.cache, "selection.json"), "w") as handle:
        json.dump(selection, handle, indent=2)
    for name in sorted(scores):
        print(f"[select] val rougeL {name:<12} {scores[name]:.4f}" + ("  <- RKL target" if name == target else ""))
    print(f"[select] student init: {init_path}")


if __name__ == "__main__":
    main()
