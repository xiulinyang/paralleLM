import argparse

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd

LANG_ORDER = ["fr", "de", "en", "ru", "fi", "pl", "zh", "ar", "tr", "ko"]
LANG_NAME = {"fr": "French", "de": "German", "en": "English", "ru": "Russian", "fi": "Finnish",
             "pl": "Polish", "zh": "Chinese", "ar": "Arabic", "tr": "Turkish", "ko": "Korean"}
TOK_ORDER = ["bpe", "unigram", "superbpe"]
TOK_COLOR = {"bpe": "#F5B731", "unigram": "#5B6FD6", "superbpe": "#7F7F7F"}
# background: language rank on that row's metric, rank 1 = darkest. Kept very light and in a hue
# (green) that none of the tokenizer lines use.
BG_DARK, BG_LIGHT = "#CDE7D3", "#FFFFFF"

ROW_ORDER = ["composite", "nll", "ks", "blimp", "xnli", "massive", "sib-200", "ud", "ud_parsing"]
ROW_LABEL = {"composite": "Composite", "nll": "NLL", "ks": "KS", "blimp": "BLiMP", "xnli": "XNLI",
             "massive": "MASSIVE", "sib-200": "SIB-200", "ud": "UD POS", "ud_parsing": "UD parsing"}


def column_for(row, cols):
    """composite -> composite_z; metric -> z_<metric> (also accepts e.g. z_massive_data)."""
    if row == "composite":
        return "composite_z" if "composite_z" in cols else None
    for c in (f"z_{row}", f"z_{row}_data"):
        if c in cols:
            return c
    return None


def strip(ax, text, side, fontsize=9):
    """ggplot-style grey strip: on top (language) or on the right (metric)."""
    kw = dict(fontsize=fontsize, fontweight="bold", ha="center", va="center",
              bbox=dict(facecolor="#EFEFEF", edgecolor="none", boxstyle="square,pad=0.35"))
    if side == "top":   # fixed offset in points, so it never overlaps the panel
        ax.annotate(text, xy=(0.5, 1), xycoords="axes fraction", xytext=(0, 0.85 * fontsize + 3),
                    textcoords="offset points", **kw)
    else:
        ax.annotate(text, xy=(1, 0.5), xycoords="axes fraction", xytext=(12, 0),
                    textcoords="offset points", rotation=270, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default='composite_rank.tsv')
    ap.add_argument("-o", "--out", default="zscore_comp.pdf")
    ap.add_argument("--rows", nargs="+", default=ROW_ORDER,
                    help="rows to draw, top to bottom (composite = composite_z)")
    ap.add_argument("--ylabel", default="Mean Z-Score Across 8 Tasks")
    ap.add_argument("--order", choices=["composite", "fixed"], default="composite",
                    help="column order: by composite language mean (default) or the fixed LANG_ORDER")
    ap.add_argument("--no_bg", action="store_true", help="disable rank-shaded backgrounds")
    args = ap.parse_args()

    df = pd.read_csv(args.tsv, sep="\t")
    df["language"] = df["language"].str.lower()
    langs = [l for l in LANG_ORDER if l in set(df["language"])] + \
            sorted(set(df["language"]) - set(LANG_ORDER))

    rows = []
    for r in args.rows:
        c = column_for(r, df.columns)
        if c is None:
            print(f"[skip row] no column for '{r}'")
        else:
            rows.append((r, c))

    # language mean per row metric -> rank (1 = best)
    lang_rank = {}
    for row, col in rows:
        m = df.groupby("language")[col].agg(max).reindex(langs)
        lang_rank[row] = m.rank(ascending=False, method="min")
    if args.order == "composite" and "composite_z" in df.columns:
        langs = list(df.groupby("language")["composite_z"].agg(max).reindex(langs)
                     .sort_values(ascending=False).index)
    n_lang = len(langs)
    bg_cmap = LinearSegmentedColormap.from_list("bg", [BG_DARK, BG_LIGHT])

    vocabs = sorted(df["vocab_size"].unique())
    xpos = {v: i for i, v in enumerate(vocabs)}   # evenly spaced, like a categorical axis
    xlab = [f"{round(v / 1000)}k" for v in vocabs]

    # one metric only (e.g. --rows composite): languages in a 2 x 5 grid with large fonts;
    # several metrics: one row per metric, one column per language (as before)
    single = len(rows) == 1
    if single:
        ncol = 5
        nrow = -(-n_lang // ncol)
        FS = dict(tick=20, strip=20, rank=20, axis=28, legend=25)
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol + 1.5, 3.4 * nrow + 1.8),
                                 sharex=True, sharey=True, squeeze=False)
        cells = [(k // ncol, k % ncol, rows[0], langs[k]) for k in range(n_lang)]
        for k in range(n_lang, nrow * ncol):
            axes[k // ncol, k % ncol].set_axis_off()
    else:
        nrow, ncol = len(rows), len(langs)
        FS = dict(tick=7.5, strip=9, rank=7, axis=11, legend=9)
        fig, axes = plt.subplots(nrow, ncol, figsize=(1.35 * ncol + 1.0, 1.55 * nrow + 1.0),
                                 sharex=True, sharey="row", squeeze=False)
        cells = [(i, j, rows[i], lang) for i in range(nrow) for j, lang in enumerate(langs)]

    for i, j, (row, col), lang in cells:
            ax = axes[i, j]
            d = df[df["language"] == lang]
            for tok in TOK_ORDER:
                t = d[d["tokenization"] == tok].dropna(subset=[col]).sort_values("vocab_size")
                if t.empty:
                    continue
                ax.plot(t["vocab_size"].map(xpos), t[col], color=TOK_COLOR[tok],
                        marker="o", ms=7 if single else 3, lw=3 if single else 1.6, label=tok)
            ax.set_xlim(-0.4, len(vocabs) - 0.6)
            ax.axhline(0, color="#666666", lw=0.8, ls=(0, (4, 3)), zorder=1)
            rk = lang_rank[row].get(lang)
            if not args.no_bg and pd.notna(rk):
                ax.set_facecolor(bg_cmap((rk - 1) / max(n_lang - 1, 1)))
                ax.text(0.04, 0.95, f"#{int(rk)}", transform=ax.transAxes, ha="left", va="top",
                        fontsize=FS["rank"], color="#4D7A58")
            ax.grid(color="#EBEBEB", lw=0.6)
            ax.set_axisbelow(True)
            for s in ax.spines.values():
                s.set_color("#333333"); s.set_linewidth(0.6)
            ax.tick_params(length=4 if single else 2, labelsize=FS["tick"])
            if single or i == 0:
                strip(ax, LANG_NAME.get(lang, lang), "top", FS["strip"])
            if not single and j == ncol - 1:
                strip(ax, ROW_LABEL.get(row, row), "right", FS["strip"])
            ax.set_ylabel("")

    bottom = [a for a in axes[-1] if a.axison]
    for ax in bottom:
        ax.set_xticks(range(len(vocabs)))
        ax.set_xticklabels(xlab, rotation=45, ha="right", rotation_mode="anchor")

    # fig.supylabel(args.ylabel, fontsize=11, x=0.005)
    H = fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 0.985, 0.985), w_pad=0.3, h_pad=1.6 if single else 0.5)
    # put the x label and legend right under the lowest tick labels (fixed gap in points)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ybot = min(fig.transFigure.inverted().transform(t.get_window_extent(r))[0][1]
               for ax in bottom for t in ax.get_xticklabels())
    W = fig.get_figwidth()
    ptw = 1 / (72 * W)                                  # 1 point in figure fraction (horizontal)
    inv = fig.transFigure.inverted()
    xleft = min(inv.transform(t.get_window_extent(r))[0][0]
                for ax in axes[:, 0] for t in ax.get_yticklabels())
    ytop = axes[0, 0].get_position().y1
    ylow = axes[-1, 0].get_position().y0
    fig.text(xleft - 6 * ptw, (ytop + ylow) / 2, args.ylabel, rotation=90,
             ha="right", va="center", fontsize=FS["axis"])

    pt = 1 / (72 * H)  # 1 point in figure fraction
    fig.text(0.5, ybot - 4 * pt, "Vocabulary Size", ha="center", va="top", fontsize=FS["axis"])
    handles, labels = {}, {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    title = plt.Line2D([], [], linestyle="none")
    fig.legend([title] + list(handles.values()), ["Tokenization"] + list(handles),
               loc="upper center", ncol=len(handles) + 1, frameon=False, fontsize=FS["legend"],
               handlelength=1.6, columnspacing=1.2,
               bbox_to_anchor=(0.5, ybot - (1.7 * FS["axis"] if single else 20) * pt))
    fig.savefig(args.out, bbox_inches="tight")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()