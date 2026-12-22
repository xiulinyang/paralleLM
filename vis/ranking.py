
import argparse
import glob
import os
import re

import pandas as pd

KEYS = ["language", "tokenization", "vocab_size", "model_size"]
HIGHER_BETTER = {"acc": True, "nll": False, "ks": False}  # prefix -> higher value = better model
AVERAGE_GROUPS = ["ks", "nll"]


def parse_name(path):
    m = re.match(r"^(acc|ks|nll)_(.+)_results\.tsv$", os.path.basename(path))
    return (m.group(1), m.group(2)) if m else (None, None)


def load(results_dir, min_n, scope):
    zs, raws = {}, {}
    for path in sorted(glob.glob(os.path.join(results_dir, "*_results.tsv"))):
        metric, name = parse_name(path)
        if metric is None:
            continue
        df = pd.read_csv(path, sep="\t")
        df["language"] = df["language"].str.lower()
        if "n" in df.columns:
            df = df[df["n"] >= min_n]
        s = df.groupby(KEYS)["value"].mean()
        if scope == "lang":
            g = s.groupby(level="language")
            z = (s - g.transform("mean")) / g.transform("std")
        else:
            z = (s - s.mean()) / s.std()
        if not HIGHER_BETTER[metric]:
            z = -z
        col = f"{metric}_{name}"
        zs[col], raws[col] = z, s
    zs, raws = pd.DataFrame(zs), pd.DataFrame(raws)

    for grp in AVERAGE_GROUPS:
        cols = [c for c in zs.columns if c.startswith(grp + "_")]
        if cols:
            s = zs[cols].mean(axis=1, skipna=False)
            zs[grp] = (s - s.mean()) / s.std()
    metric_cols = [c for c in zs.columns if c.startswith("acc_")] + [g for g in AVERAGE_GROUPS if g in zs]
    final = zs[metric_cols].rename(columns=lambda c: c.removeprefix("acc_"))
    return final, raws


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--metrics", nargs="+", default=None,
                    help="metrics entering the composite (default: all), e.g. --metrics massive sib-200 ud xnli")
    ap.add_argument("--scope", choices=["lang", "global"], default="global")
    ap.add_argument("--min_n", type=int, default=1)
    ap.add_argument("-o", "--out", default="composite_rank.tsv")
    args = ap.parse_args()

    z, raw = load('results', args.min_n, args.scope)
    metrics = args.metrics or list(z.columns)
    missing = set(metrics) - set(z.columns)
    if missing:
        raise SystemExit(f"unknown metrics {missing}; available: {list(z.columns)}")
    z_all = z                     # every metric, written out for plotting
    z = z[metrics]                # metrics entering the composite
    # raw files belonging to the selected metrics (xnli -> acc_xnli, nll -> nll_*, ks -> ks_*)
    raw = raw[[c for c in raw.columns
               if c.removeprefix("acc_") in metrics or c.split("_")[0] in metrics]]

    comp = pd.DataFrame({"composite_z": z.mean(axis=1), "n_metrics": z.notna().sum(axis=1)})
    comp = comp[comp["n_metrics"] > 0]
    # if not args.allow_partial:
    #     comp = comp[comp["n_metrics"] == len(metrics)]
    out = comp.join(z_all.add_prefix("z_")).join(raw.add_prefix("raw_")).reset_index()
    out = out.sort_values("composite_z", ascending=False)
    out.to_csv(args.out, sep="\t", index=False, float_format="%.4f")

    show = ["language", "tokenization", "vocab_size", "composite_z", "n_metrics"]
    pd.set_option("display.width", 220)
    print(f"metrics: {metrics}   scope={args.scope}   LMs={len(out)}\n")
    print("== top 5 ==");      print(out[show].head(100).to_string(index=False))
    print("\n== bottom 5 =="); print(out[show].tail(20).to_string(index=False))

    def lab(r):
        base = f"{r.tokenization}_{r.vocab_size}"
        return base if args.scope == "lang" else f"{r.language}_{base}"

    def gap_rows(d):
        b, w = d.iloc[0], d.iloc[-1]
        row = {"best": lab(b), "worst": lab(w), "gap_z": b.composite_z - w.composite_z, "n_LMs": len(d)}
        for m in metrics:
            row[f"dz_{m}"] = b[f"z_{m}"] - w[f"z_{m}"]
        for c in raw.columns:  # original units, best - worst (nll/ks: negative = best is lower)
            row[f"d_{c}"] = b[f"raw_{c}"] - w[f"raw_{c}"]
        return pd.Series(row)

    fmt = lambda x: f"{x:.3f}"
    if args.scope == "lang":
        per = out.groupby("language", sort=True).apply(gap_rows, include_groups=False)
        print("\n== best vs worst within each language ==")
        print(per.T.to_string(float_format=fmt))
    else:
        print("\n== best vs worst overall (dz_* = z gap, d_* = raw value gap, best - worst) ==")
        print(gap_rows(out).to_string(float_format=fmt))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()