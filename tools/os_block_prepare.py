"""Download everything the OS-VDKL block pipeline needs (download only, nothing is uploaded).

Usage: python tools/os_block_prepare.py --protocol B

Each asset is skipped when its marker file already exists, so a re-run only
fetches what is missing.

  teacher      MiniLLM/teacher-gpt2-1.5B      -> results/gpt2/train/sft/gpt2-xlarge
  init student MiniLLM/init-gpt2-120M         -> results/gpt2/train/init/gpt2-base   (protocol B)
  raw student  gpt2                           -> checkpoints/gpt2-base               (protocol A)
  dolly        MiniLLM/dolly-processed        -> processed_data/dolly/full/gpt2
  openwebtext  MiniLLM/openwebtext-processed  -> processed_data/openwebtext/gpt2/512/10M  (protocol B)
  eval sets    MiniLLM/{dolly,self-inst,Vicuna,sinst,uinst} -> data/...
"""

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def assets(protocol):
    items = [
        ("teacher", "MiniLLM/teacher-gpt2-1.5B", "model", "results/gpt2/train/sft/gpt2-xlarge", None, "config.json"),
        ("dolly-processed", "MiniLLM/dolly-processed", "dataset", "processed_data/dolly", ["full/gpt2/*"],
         "full/gpt2/valid.jsonl"),
        ("eval-dolly", "MiniLLM/dolly", "dataset", "data/dolly", None, None),
        ("eval-self-inst", "MiniLLM/self-inst", "dataset", "data/self-inst", None, None),
        ("eval-vicuna", "MiniLLM/Vicuna", "dataset", "data/vicuna", None, None),
        ("eval-sinst", "MiniLLM/sinst", "dataset", "data/sinst", None, None),
        ("eval-uinst", "MiniLLM/uinst", "dataset", "data/uinst", None, None),
    ]
    if protocol == "B":
        items += [
            ("init-student", "MiniLLM/init-gpt2-120M", "model", "results/gpt2/train/init/gpt2-base", None, "config.json"),
            ("openwebtext", "MiniLLM/openwebtext-processed", "dataset", "processed_data/openwebtext/gpt2/512/10M",
             None, None),
        ]
    else:
        items += [("raw-student", "gpt2", "model", "checkpoints/gpt2-base", None, "config.json")]
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["A", "B"], default="B")
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    failed = []
    for name, repo, repo_type, local, patterns, check in assets(args.protocol):
        local_dir = os.path.join(ROOT, local)
        marker = os.path.join(local_dir, ".os_block_ready")
        if os.path.exists(marker):
            print(f"[prepare] {name}: present", flush=True)
            continue
        print(f"[prepare] {name}: downloading {repo} -> {local}", flush=True)
        try:
            snapshot_download(repo, repo_type=repo_type, local_dir=local_dir, allow_patterns=patterns)
        except Exception as exc:  # keep going so one failure lists every missing asset
            print(f"[prepare] {name}: FAILED ({exc})", flush=True)
            failed.append(name)
            continue
        if check is not None and not os.path.exists(os.path.join(local_dir, check)):
            print(f"[prepare] {name}: {check} missing after download", flush=True)
            failed.append(name)
            continue
        with open(marker, "w") as handle:
            handle.write(repo + "\n")
    if failed:
        sys.exit(f"[prepare] failed: {', '.join(failed)}")
    print("[prepare] all assets ready", flush=True)


if __name__ == "__main__":
    main()
