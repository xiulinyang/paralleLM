import argparse
import glob
import os
import re

import pandas as pd

KEYS = ["language", "tokenization", "vocab_size", "model_size"]
# prefix -> True if higher value = better model
HIGHER_BETTER = {"acc": True, "las": True, "nll": False, "ks": False}
# metrics whose files get averaged into one column (unless listed in --split)
AVERAGE_GROUPS = ["ks", "nll"]


def parse_name(path):
    m = re.match(r"^(acc|las|ks|nll)_(.+)_results\.tsv$", os.path.basename(path))
    return (m.group(1), m.group(2)) if m else (None, None)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--min_n", type=int, default=1,
                    help="drop rows with fewer finetuning seeds (only for files with an n column)")
    ap.add_argument("--within_lang", action="store_true",
                    help="z-score within file x language instead of within file")
    ap.add_argument("--split", nargs="*", default=['nll'], choices=AVERAGE_GROUPS,
                    help="keep these groups' files as separate columns instead of averaging, e.g. --split nll")
    ap.add_argument("-o", "--out", default="metric_correlation")
    args = ap.parse_args()

    zs = {}  # column name -> Series indexed by KEYS
    for path in sorted(glob.glob(os.path.join('results', "*_results.tsv"))):
        metric, name = parse_name(path)
        if metric is None:
            print(f"[skip] {path}")
            continue
        df = pd.read_csv(path, sep="\t")
        df["language"] = df["language"].str.lower()
        if "n" in df.columns:
            df = df[df["n"] >= args.min_n]
        dup = df.duplicated(KEYS, keep=False)
        if dup.any():
            print(f"[warn] {os.path.basename(path)}: {dup.sum()} rows share the same model key; averaging them")
        s = df.groupby(KEYS)["value"].mean()

        if args.within_lang:
            g = s.groupby(level="language")
            z = (s - g.transform("mean")) / g.transform("std")
        else:
            z = (s - s.mean()) / s.std()
        if not HIGHER_BETTER[metric]:
            z = -z

        col = f"{metric}_{name}"
        zs[col] = z
        print(f"{col:>22s}  models={len(s):4d}  data_size={sorted(df['data_size'].astype(str).unique())}"
              f"  {'higher' if HIGHER_BETTER[metric] else 'lower'}=better")

    wide = pd.DataFrame(zs)

    # average ks_* and nll_* files into one column each, unless the group is in --split
    final_cols = [c for c in wide.columns if c.startswith(("acc_", "las_"))]
    for grp in AVERAGE_GROUPS:
        cols = [c for c in wide.columns if c.startswith(grp + "_")]
        if not cols:
            continue
        if grp in args.split:
            final_cols += cols                                   # e.g. nll_flores, nll_parallel10, nll_pud
            print(f"{grp}: kept separate {cols}")
        else:
            wide[grp] = wide[cols].mean(axis=1, skipna=False)    # only models present in all files of the group
            final_cols.append(grp)
            print(f"{grp}: averaged {cols}")
    final = wide[final_cols].rename(columns=lambda c: c.removeprefix("acc_").removeprefix("las_"))

    rho = final.corr(method="spearman")
    n = final.notna().astype(int).T @ final.notna().astype(int)

    wide.reset_index().to_csv(f"{args.out}_z.tsv", sep="\t", index=False, float_format="%.4f")
    rho.to_csv(f"{args.out}_spearman.tsv", sep="\t", float_format="%.3f")
    print("\n== Spearman (higher z = better on every metric) ==")
    print(rho.round(3).to_string())
    print("\n== n models per pair ==")
    print(n.to_string())
    print(f"\n-> {args.out}_spearman.tsv, {args.out}_z.tsv")


if __name__ == "__main__":
    main()