import argparse
import csv
import re
from glob import glob
from pathlib import Path

import pandas as pd

TOKENIZERS = {"bpe", "unigram", "superbpe"}
EXTRA_LRS = [1e-6, 5e-6, 8e-6, 1e-5, 2e-5, 1e-4, 2e-4, 5e-4]
EXTRA_BSS = [2, 4, 8, 16, 32, 64, 128]
CONFIG = ["language", "tokenizer", "vocab_size", "strategy"]
REQUIRED = {"language", "strategy", "val_las_clas", "batch_size", "learning_rate"}
FNAME_RE = re.compile(r"training_log_gpt2_[a-z]+_[A-Za-z]+_([^_]+)_(\d+)_")


def norm_lr(x: float) -> float:
    return float(f"{x:.6g}")


def load_logs(data_root: Path, model_name: str, strategy: str) -> pd.DataFrame:
    files = sorted(glob(str(data_root / "logs" / f"training_log_{model_name}*_pretrained.csv")))
    if not files:
        raise FileNotFoundError(f"No training_log_{model_name}*.csv under {data_root / 'logs'}")

    frames = []
    for f in files:
        m = FNAME_RE.search(Path(f).name)
        if not m or m.group(1).lower() not in TOKENIZERS:
            continue
        try:
            d = pd.read_csv(f, on_bad_lines="skip")
        except Exception as e:
            print(f"Skipping {f}: {e}")
            continue
        if not REQUIRED.issubset(d.columns):
            continue

        d = d.copy()
        d["tokenizer"] = m.group(1).lower()
        d["vocab_size"] = int(m.group(2))
        d["language"] = d["language"].astype(str).str.strip().str.upper()
        d["strategy"] = d["strategy"].astype(str).str.strip().str.lower()
        for c in ["val_las_clas", "batch_size", "learning_rate"]:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d = d.dropna(subset=["val_las_clas", "batch_size", "learning_rate"])
        d = d[(d["strategy"] == strategy) & (d["batch_size"] % 1 == 0)]
        if d.empty:
            continue
        d["batch_size"] = d["batch_size"].astype(int)
        d["learning_rate"] = d["learning_rate"].map(norm_lr)
        frames.append(d)

    if not frames:
        raise ValueError("No valid training results were found.")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("project_name", type=Path, help="Project directory containing logs/.")
    p.add_argument("model_name", help="Model name prefix used in the log file names.")
    p.add_argument("--strategies", default="full")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    df = load_logs(args.project_name, args.model_name, args.strategies)

    # Full axes: every value seen in the logs plus the extra values, sorted.
    lr_axis = sorted(set(df["learning_rate"]) | {norm_lr(x) for x in EXTRA_LRS})
    bs_axis = sorted(set(df["batch_size"]) | set(EXTRA_BSS))
    print("LR axis:", ", ".join(f"{x:.0e}" for x in lr_axis))
    print("BS axis:", ", ".join(str(x) for x in bs_axis))

    # Best epoch per (config, lr, bs)
    combo = (df.groupby(CONFIG + ["learning_rate", "batch_size"])["val_las_clas"]
               .max().reset_index())

    rows, n_edge, n_gap, at_axis_end = [], 0, 0, []
    for cfg, g in combo.groupby(CONFIG):
        done = set(zip(g["learning_rate"], g["batch_size"]))   # combos this config has run
        own_lrs, own_bss = sorted(g["learning_rate"].unique()), sorted(g["batch_size"].unique())

        best = g.loc[g["val_las_clas"].idxmax()]
        best_lr, best_bs = best["learning_rate"], int(best["batch_size"])
        i, j = lr_axis.index(best_lr), bs_axis.index(best_bs)

        for a, b in [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]:
            if not (0 <= a < len(lr_axis) and 0 <= b < len(bs_axis)):
                at_axis_end.append(cfg)          # no more values in this direction
                continue
            lr, bs = lr_axis[a], bs_axis[b]
            if (lr, bs) in done:
                continue
            # "edge": the neighbour lies outside what this config has tried; "gap": inside it
            outside = lr < own_lrs[0] or lr > own_lrs[-1] or bs < own_bss[0] or bs > own_bss[-1]
            n_edge += outside
            n_gap += not outside
            rows.append({**dict(zip(CONFIG, cfg)),
                         "learning_rate": f"{lr:.12g}",
                         "batch_size": bs})

    out = args.project_name / "logs" / f"search_{args.model_name}_{args.seed}.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = CONFIG + ["learning_rate", "batch_size"]
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    print(f"Found {len(rows)} additional candidates ({n_edge} beyond the grid edge, {n_gap} gaps inside).")
    if at_axis_end:
        cfgs = sorted({"_".join(map(str, c)) for c in at_axis_end})
        print(f"Best sits at the end of the full axis for {len(cfgs)} configs "
              f"(add more EXTRA values if needed): {', '.join(cfgs)}")
    print(f"Saved to: {out}")


if __name__ == "__main__":
    main()
