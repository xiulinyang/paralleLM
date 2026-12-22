import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ZERO_SHOT = ["nll", "ks", "blimp"]
FINETUNE  = ["xnli", "massive_data", "massive", "sib-200", "ud", "ud_parsing"]
ORDER = ZERO_SHOT + FINETUNE
# (task, dataset); dataset = None -> single line
LABEL = {"nll": ("NLL", None), "ks": ("KS", "Parallel10"),
         "blimp": ("Minimal pairs", "MultiBLiMP"),
         "xnli": ("NLI", "XNLI"),
         "massive": ("Intent classification", "MASSIVE"),
         "sib-200": ("Topic classification", "SIB-200"),
         "ud": ("POS tagging", "Parallel-UD"),
         "ud_parsing": ("Dependency parsing", "Parallel-UD")}
DATASET = {"flores_plus": "FLORES+", "parallel10": "Parallel10", "pud": "PUD"}

CMAP = LinearSegmentedColormap.from_list("rdbu", ["#3B82D6", "#FFFFFF", "#E4502F"])
TASK_FS, DS_FS, DS_COLOR = 9, 7, "#808080"


def label(c):
    if c in LABEL:
        return LABEL[c]
    for p in ("nll", "ks"):
        if c.startswith(p + "_"):
            ds = c[len(p) + 1:]
            return LABEL[p][0], DATASET.get(ds, ds)
    return c, None

def base(c):
    for p in ORDER:
        if c == p or c.startswith(p + "_"):
            return p
    return c

def order_cols(cols):
    rank = {t: i for i, t in enumerate(ORDER)}
    return sorted(cols, key=lambda c: (rank.get(base(c), len(ORDER)), c))

def two_line(ax, pos, task, ds, axis):
    """task on top (normal), dataset below (small, grey). Drawn as two texts."""
    gap = 4.6   # half the distance between the two lines, in points
    if axis == "y":
        xy, xyc = (0, pos), ("axes fraction", "data")
        kw = dict(ha="right", va="center")
        base_off = np.array([-5.0, 0.0]); up = np.array([0.0, 1.0])
    else:  # x labels rotated 45 deg, right-anchored
        xy, xyc = (pos, 0), ("data", "axes fraction")
        kw = dict(ha="right", va="center", rotation=45, rotation_mode="anchor")
        base_off = np.array([0.0, -6.0]); up = np.array([-np.sqrt(.5), np.sqrt(.5)])
    if ds is None:
        ax.annotate(task, xy, xycoords=xyc, xytext=base_off, textcoords="offset points",
                    fontsize=TASK_FS, **kw)
        return
    ax.annotate(task, xy, xycoords=xyc, xytext=base_off + gap * up, textcoords="offset points",
                fontsize=TASK_FS, **kw)
    ax.annotate(ds, xy, xycoords=xyc, xytext=base_off - gap * up, textcoords="offset points",
                fontsize=DS_FS, color=DS_COLOR, **kw)

def draw(ax, rho, title):
    cols = order_cols(list(rho.columns))
    rho = rho.loc[cols, cols]
    k = len(cols)
    mask = np.triu(np.ones((k, k), bool))        # hide diagonal + upper triangle
    im = ax.imshow(np.ma.array(rho.values, mask=mask), cmap=CMAP, vmin=-1, vmax=1)
    for i in range(k):
        for j in range(i):
            v = rho.values[i, j]
            ax.text(j, i, f"{v:.2f}".replace("0.", ".").replace("-.", "−."), ha="center", va="center",
                    fontsize=8.5, color="white" if abs(v) > 0.6 else "#222222")
    labs = []
    for c in cols:
        t, d = label(c)
        labs.append((t + ("*" if base(c) in ZERO_SHOT else ""), d))
    ax.set_xticks([]); ax.set_yticks([])
    for j in range(k - 1):
        two_line(ax, j, *labs[j], axis="x")
    for i in range(1, k):
        two_line(ax, i, *labs[i], axis="y")
    ax.set_xlim(-0.5, k - 1.5); ax.set_ylim(k - 0.5, 0.5)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=10, fontweight="bold", pad=6)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsvs", nargs="+", default=["metric_correlation_spearman.tsv"])
    ap.add_argument("--titles", nargs="+", default=None)
    ap.add_argument("-o", "--out", default="corr.pdf")
    args = ap.parse_args()
    titles = args.titles or [None] * len(args.tsvs)

    n = len(args.tsvs)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n + 0.8, 3.7), squeeze=False,
                             gridspec_kw={"wspace": 0.75})
    for ax, path, t in zip(axes[0], args.tsvs, titles):
        im = draw(ax, pd.read_csv(path, sep="\t", index_col=0), t)
    cb = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.75, pad=0.03)
    cb.set_label("Spearman ρ", fontsize=9)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, length=0)
    fig.savefig(args.out, bbox_inches="tight")

    print(f"-> {args.out}")


if __name__ == "__main__":
    main()