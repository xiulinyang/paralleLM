import glob, os, re, sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb

RESULT_DIR = sys.argv[1] if len(sys.argv) > 1 else 'results/scale'
SKIP = re.compile(r"^nll_(parallel|in_domain)")     # in-domain test sets
TOK_COLOR = {"bpe": "#F5B731", "unigram": "#5B6FD6", "superbpe": "#7F7F7F"}
TOK_ORDER = ["bpe", "unigram", "superbpe"]
LIGHT = 0.55                     # how much the small vocab is blended with white
HIGHER_BETTER = {"acc": True, "las": True, "nll": False, "ks": False}
# x axis: (data_size, model_size) from left to right, with tick labels
COND = [("parallel3-100", "small"), ("parallel3-100", "medium"), ("parallel3", "small"), ("parallel3", "medium")]
COND_LABEL = ["100\nS", "100\nM", "380\nS", "380\nM"]
LANG_NAME = {"EN": "English", "ZH": "Chinese", "AR": "Arabic", "FR": "French", "DE": "German",
             "RU": "Russian", "FI": "Finnish", "PL": "Polish", "TR": "Turkish", "KO": "Korean"}
ROW_ORDER = ["composite", "nll", "ks", "blimp", "xnli", "massive_data", "sib-200", "ud", "ud_parsing"]
ROW_LABEL = {"composite": "Composite", "nll": "NLL", "ks": "KS", "blimp": "MultiBLiMP", "xnli": "XNLI",
             "massive_data": "MASSIVE", "sib-200": "SIB-200", "ud": "UD POS", "ud_parsing": "UD parsing"}
# row groups, top to bottom (tasks without data are dropped)
# one figure per group: (output file name, rows)
GROUPS = [("scale_composite", ["composite"]),
          ("scale_zeroshot", ["nll", "ks", "blimp"]),
          ("scale_finetune", ["xnli", "massive_data", "sib-200", "ud", "ud_parsing"])]


def strip(ax, text, side):
    """grey strip without border: on top (language) or on the right (task), as in plot_zscore.py."""
    kw = dict(fontsize=9, fontweight="bold", ha="center", va="center",
              bbox=dict(facecolor="#EFEFEF", edgecolor="none", boxstyle="square,pad=0.35"))
    if side == "top":
        ax.annotate(text, xy=(0.5, 1), xycoords="axes fraction", xytext=(0, 10),
                    textcoords="offset points", **kw)
    else:
        ax.annotate(text, xy=(1, 0.5), xycoords="axes fraction", xytext=(12, 0),
                    textcoords="offset points", rotation=270, **kw)


def shade(hex_colour, light):
    r, g, b = to_rgb(hex_colour)
    return tuple(c + (1 - c) * light for c in (r, g, b))


# ---------------------------------------------------------------- load + z
frames = []
for path in sorted(glob.glob(os.path.join(RESULT_DIR, "*_results.tsv"))):
    name = os.path.basename(path)
    m = re.match(r"^(acc|las|nll|ks)_(.+)_results\.tsv$", name)
    if not m or SKIP.match(name):
        print("skip", name) if m else None
        continue
    d = pd.read_csv(path, sep="\t")
    d["prefix"], d["benchmark"] = m.group(1), m.group(2)
    frames.append(d)
    print(f"{name}: {len(d)} models")
df = pd.concat(frames, ignore_index=True)
df["language"] = df["language"].str.upper()
KEY = ["language", "model_size", "data_size", "tokenization", "vocab_size"]

df["z"] = df.groupby(["prefix", "benchmark"])["value"].transform(lambda x: (x - x.mean()) / x.std())
df.loc[~df["prefix"].map(HIGHER_BETTER), "z"] *= -1
df["task"] = df["benchmark"].where(~df["prefix"].isin(["nll", "ks"]), df["prefix"])
z = df.groupby(KEY + ["task"])["z"].mean().unstack("task")
z["composite"] = z.mean(axis=1)
z = z.reset_index()
z.to_csv("scale_z.tsv", sep="\t", index=False)

rows = [r for r in ROW_ORDER if r in z.columns] + sorted(set(z.columns) - set(ROW_ORDER) - set(KEY))
langs = list(z.groupby("language")["composite"].max().sort_values(ascending=False).index)
vocabs = sorted(z["vocab_size"].unique())
xpos = {c: i for i, c in enumerate(COND)}
z["x"] = [xpos.get((d, s), np.nan) for d, s in zip(z["data_size"], z["model_size"])]
if z["x"].isna().any():
    print("conditions not in COND:", z.loc[z["x"].isna(), ["data_size", "model_size"]].drop_duplicates().values.tolist())

# ---------------------------------------------------------------- plot
groups = [(name, [r for r in rs if r in z.columns]) for name, rs in GROUPS]
extra = [r for r in rows if not any(r in rs for _, rs in groups)]
if extra:
    groups.append(("scale_other", extra))
groups = [(n, rs) for n, rs in groups if rs]
ncol = len(langs)
def vlabel(v):
    return f"{v // 1000}k" if v % 1000 == 0 else f"{v // 1024}k"   # 32000 or 32768 -> 32k

tok_handles = [plt.Line2D([], [], color=TOK_COLOR[t], lw=2.2, marker="o", ms=4, label=t)
               for t in TOK_ORDER]
vocab_handles = [plt.Line2D([], [], color=shade("#555555", LIGHT * (1 - k / max(1, len(vocabs) - 1))),
                            lw=2.2, marker="o", ms=4, label=vlabel(v))
                 for k, v in enumerate(vocabs)]

for fname, grows in groups:
    fig, axes = plt.subplots(len(grows), ncol, figsize=(1.35 * ncol + 1.0, 1.55 * len(grows) + 0.6),
                             sharex=True, sharey="row", squeeze=False)
    for i, row in enumerate(grows):
        for j, lang in enumerate(langs):
            ax = axes[i, j]
            g = z[z["language"] == lang]
            for tok in TOK_ORDER:
                for k, v in enumerate(vocabs):
                    h = g[(g["tokenization"] == tok) & (g["vocab_size"] == v)].sort_values("x")
                    if h.empty:
                        continue
                    light = LIGHT * (1 - k / max(1, len(vocabs) - 1))     # smallest vocab = lightest
                    ax.plot(h["x"], h[row], color=shade(TOK_COLOR[tok], light), lw=1.6, marker="o", ms=3)
            ax.axhline(0, color="#666666", lw=0.8, ls=(0, (4, 3)), zorder=1)
            ax.set_xlim(-0.4, len(COND) - 0.6)
            ax.grid(color="#EBEBEB", lw=0.6)
            ax.set_axisbelow(True)
            for sp in ax.spines.values():
                sp.set_color("#333333"); sp.set_linewidth(0.6)
            ax.tick_params(length=2, labelsize=7.5)
            if i == 0:
                strip(ax, LANG_NAME.get(lang, lang), "top")
            if j == ncol - 1:
                strip(ax, ROW_LABEL.get(row, row), "right")
    for ax in axes[-1]:
        ax.set_xticks(range(len(COND)))
        ax.set_xticklabels(COND_LABEL)

    fig.tight_layout(rect=(0, 0, 0.985, 0.985), w_pad=0.3, h_pad=0.5)
    # axis titles and legend at a fixed distance (in points) from the tick labels
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    W, H = fig.get_figwidth(), fig.get_figheight()
    pt_h, pt_w = 1 / (72 * H), 1 / (72 * W)
    ybot = min(inv.transform(t.get_window_extent(r))[0][1] for ax in axes[-1] for t in ax.get_xticklabels())
    xleft = min(inv.transform(t.get_window_extent(r))[0][0] for ax in axes[:, 0] for t in ax.get_yticklabels())
    ymid = (axes[0, 0].get_position().y1 + axes[-1, 0].get_position().y0) / 2
    fig.text(xleft - 6 * pt_w, ymid, "Mean Z-Score\n Across 8 Tasks", rotation=90, ha="right", va="center", fontsize=11)
    # right edge of the task strips (annotations live in ax.texts)
    xright = max(inv.transform(t.get_window_extent(r))[1][0] for ax in axes[:, -1] for t in ax.texts)
    ymid_all = (axes[0, -1].get_position().y1 + axes[-1, -1].get_position().y0) / 2
    lx = xright + 10 * pt_w
    common = dict(frameon=False, fontsize=9, title_fontsize=9, borderaxespad=0,
                  handlelength=1.6, alignment="left")
    fig.legend(handles=tok_handles, title="Tokenization", loc="lower left",
               bbox_to_anchor=(lx, ymid_all + 6 * pt_h), **common)
    fig.legend(handles=vocab_handles, title="Vocab size", loc="upper left",
               bbox_to_anchor=(lx, ymid_all - 6 * pt_h), **common)
    fig.savefig(f"{fname}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"-> {fname}.pdf  ({', '.join(grows)})")
print("-> scale_z.tsv")