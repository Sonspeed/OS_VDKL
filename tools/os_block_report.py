"""Compare the pipeline's ROUGE-L with the WASD paper tables.

Usage:
  python tools/os_block_report.py --protocol B --out <run>/report \
      --run "OS-VDKL 2-phase=<parse_result summary .txt>" [--run "label=<summary .txt>" ...]

The summaries are the files ``parse_result.py`` writes to
``results/gpt2/eval_main/_summary/`` (mean and std over seeds 10..50).
Reference rows are copied from WASD (arXiv 2610.07706): Table 3 (main setting,
GPT-2 XL 1.5B -> GPT-2 Base 0.1B) for protocol B, Table 2 (no pretraining loss,
no SFT init, no on-policy) for protocol A.
"""

import argparse
import json
import os
import re

COLUMNS = ["Dolly", "SelfInst", "Vicuna", "S-NI", "UnNI"]
SUMMARY_KEYS = ["dolly-512", "self_inst-512", "vicuna-512", "sinst_11_-512", "uinst_11_-512"]

TEACHER = [26.93, 14.77, 16.43, 27.19, 31.43]

WASD_TABLE3 = {  # protocol B
    "GKD": [23.86, 11.21, 14.63, 19.43, 22.28],
    "TAID": [25.44, 12.55, 16.65, 24.45, 26.70],
    "DistiLLM (SKL)": [25.39, 12.42, 16.21, 25.13, 26.94],
    "DistiLLM (SRKL)": [25.10, 12.01, 17.40, 25.39, 26.40],
    "ABKD": [26.15, 12.56, 17.24, 27.07, 29.03],
    "CSD": [25.91, 12.97, 16.80, 26.90, 28.51],
    "AMiD": [26.39, 14.18, 16.81, 29.11, 30.78],
    "WASD": [27.07, 14.34, 17.25, 29.60, 31.86],
}

WASD_TABLE2 = {  # protocol A
    "KL": [23.33, 10.43, 15.34, 17.42, 19.34],
    "RKL": [24.62, 11.31, 15.97, 21.42, 23.82],
    "Sym-KL": [23.32, 10.81, 15.41, 20.12, 21.23],
    "Jeffrey": [22.84, 10.84, 15.30, 20.57, 22.66],
    "TV": [24.08, 10.83, 14.68, 25.57, 27.51],
    "GJS": [24.64, 11.64, 14.96, 24.31, 26.09],
    "SKL": [24.51, 12.00, 15.00, 20.26, 22.83],
    "SRKL": [24.68, 12.60, 15.15, 22.39, 24.26],
    "alpha-beta": [24.05, 10.88, 15.87, 19.31, 21.50],
    "CSD": [25.06, 12.75, 16.42, 25.86, 27.19],
    "WASD": [25.60, 12.88, 15.98, 28.63, 29.27],
}

LINE = re.compile(r"^\s*(\S+)\s*\|\s*([0-9.]+)\s*\(([0-9.]+)\)")


def read_summary(path):
    means, stds = {}, {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            match = LINE.match(line)
            if match:
                means[match.group(1)] = float(match.group(2))
                stds[match.group(1)] = float(match.group(3))
    missing = [k for k in SUMMARY_KEYS if k not in means]
    if missing:
        raise SystemExit(f"{path} lacks {missing}")
    return [means[k] for k in SUMMARY_KEYS], [stds[k] for k in SUMMARY_KEYS]


def avg(values):
    return sum(values) / len(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["A", "B"], default="B")
    parser.add_argument("--run", action="append", required=True, help="label=path/to/summary.txt")
    parser.add_argument("--out", required=True, help="output path without extension (.md and .json are written)")
    args = parser.parse_args()

    table = WASD_TABLE3 if args.protocol == "B" else WASD_TABLE2
    ref_name = "Table 3" if args.protocol == "B" else "Table 2"
    wasd = table["WASD"]

    ours = []
    for item in args.run:
        label, path = item.split("=", 1)
        means, stds = read_summary(path)
        ours.append({"label": label, "summary": os.path.abspath(path), "mean": means, "std": stds, "avg": avg(means)})

    lines = [
        f"# ROUGE-L vs WASD {ref_name} (GPT-2 XL 1.5B -> GPT-2 Base 0.1B, protocol {args.protocol})",
        "",
        "Mean over evaluation seeds 10, 20, 30, 40, 50. Paper rows are copied from WASD (arXiv 2610.07706).",
        "",
        "| Method | " + " | ".join(COLUMNS) + " | Avg |",
        "|---|" + "---|" * (len(COLUMNS) + 1),
        "| Teacher (paper) | " + " | ".join(f"{v:.2f}" for v in TEACHER) + f" | {avg(TEACHER):.2f} |",
    ]
    for name, values in table.items():
        lines.append(f"| {name} (paper) | " + " | ".join(f"{v:.2f}" for v in values) + f" | {avg(values):.2f} |")
    for run in ours:
        cells = [f"**{m:.2f}** ± {s:.2f}" for m, s in zip(run["mean"], run["std"])]
        lines.append(f"| **{run['label']}** | " + " | ".join(cells) + f" | **{run['avg']:.2f}** |")
    lines += ["", "Difference from WASD (paper):", ""]
    lines.append("| Method | " + " | ".join(COLUMNS) + " | Avg |")
    lines.append("|---|" + "---|" * (len(COLUMNS) + 1))
    for run in ours:
        deltas = [m - w for m, w in zip(run["mean"], wasd)]
        lines.append(
            f"| {run['label']} | " + " | ".join(f"{d:+.2f}" for d in deltas) + f" | {run['avg'] - avg(wasd):+.2f} |"
        )
    lines += [
        "",
        "Note: paper numbers come from the authors' hardware. Rerun WASD on the same machine "
        "(scripts/gpt2/wasd/) before drawing conclusions from differences under about 0.5 ROUGE-L.",
    ]
    text = "\n".join(lines) + "\n"
    with open(args.out + ".md", "w") as handle:
        handle.write(text)
    with open(args.out + ".json", "w") as handle:
        json.dump({"protocol": args.protocol, "reference": f"WASD {ref_name}", "paper": table,
                   "teacher_paper": TEACHER, "runs": ours}, handle, indent=2)
    print(text)


if __name__ == "__main__":
    main()
