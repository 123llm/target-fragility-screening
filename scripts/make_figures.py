"""Generate the result figures of the paper from machine results only (no hand-entered numbers).

Input:  results/S10/e_phase.json, results/S10/secondary.json, results/S4C/selections.json
Output: figures/results/{calib,n1_forest,d1_heatmap,reliability,rsvqa_scatter,precision}.{pdf,svg}
        and figures/results/PROVENANCE.txt (source files + sha256). Exits non-zero and writes nothing if an input
        is missing. Style (revision 2): boxed panels with grey facet strips, navy/red palette, printed values and
        "(a)/(b)" sub-labels, following the result figures of the reference paper chosen by the authors.
  python scripts/make_figures.py
"""
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pipeline as P  # noqa: E402
EPH, SEL = P.EPHASE_OUT, P.SELECTIONS
SEC = ROOT / "results" / "S10" / "secondary.json"
OUT = ROOT / "figures" / "results"

NAVY, RED, ORANGE, GREY = "#34558f", "#e2493b", "#f0953f", "#8c8c8c"
INK, INK2, FRAME, GRID, STRIP, SHADE = "#1a1a1a", "#4d4d4d", "#3a3a3a", "#e9e9e9", "#e3e3e3", "#efefef"
SHORT = {"eva_vit_g_blip2opt": "EVA", "clip_vit_l_llava": "CLIP", "qwen2vl_vit": "QwenViT", "llava": "LLaVA",
         "instructblip": "InstructBLIP", "blip2opt": "BLIP-2 OPT", "blip2t5": "BLIP-2 T5", "minigptv2": "MiniGPT-v2",
         "qwen2vl": "Qwen2-VL"}
FAM = {"F1": "F1 source spectral", "F3": "F3 target margin", "F4": "F4 random sensitivity"}
VSTYLE = {"superior": (RED, "D", "superior"), "no_increment": (NAVY, "s", "no increment"),
          "inconclusive": (GREY, "o", "inconclusive")}

# Nimbus Sans (URW Helvetica clone) converted to TrueType outlines (figures/fonts/*.ttf, derived from
# /usr/share/fonts/opentype/urw-base35 with fontTools cu2qu) so that the PDFs embed genuine TrueType fonts
for f in ("NimbusSans-Regular.ttf", "NimbusSans-Bold.ttf", "NimbusSans-Italic.ttf"):
    p = ROOT / "figures" / "fonts" / f
    if p.exists():
        font_manager.fontManager.addfont(str(p))
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"], "mathtext.fontset": "custom",
    "mathtext.rm": "Nimbus Sans", "mathtext.it": "Nimbus Sans:italic", "mathtext.bf": "Nimbus Sans:bold",
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.2, "ytick.labelsize": 6.2,
    "legend.fontsize": 6.5, "axes.edgecolor": FRAME, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "axes.labelcolor": INK, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2,
    "ytick.major.size": 2, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02})


def label(k):
    s, t = k.split(":", 1)[1].split("->")
    return f"{SHORT[s]}$\\rightarrow${SHORT[t]}"


def box(ax, grid="both"):
    """Boxed panel with a light grid (all four spines kept)."""
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(FRAME)
        s.set_linewidth(0.6)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.45)
    ax.set_axisbelow(True)


def strip_top(ax, text, h=0.085):
    ax.add_patch(Rectangle((0, 1), 1, h, transform=ax.transAxes, facecolor=STRIP, edgecolor=FRAME, lw=0.6,
                           clip_on=False))
    ax.text(0.5, 1 + h / 2, text, transform=ax.transAxes, ha="center", va="center", fontsize=6.8, color=INK)


def strip_right(ax, text, w=0.055):
    ax.add_patch(Rectangle((1, 0), w, 1, transform=ax.transAxes, facecolor=STRIP, edgecolor=FRAME, lw=0.6,
                           clip_on=False))
    ax.text(1 + w / 2, 0.5, text, transform=ax.transAxes, ha="center", va="center", rotation=270, fontsize=6.8)


def sublabel(ax, text, dy=-24):
    ax.annotate(text, (0.5, 0), xycoords="axes fraction", xytext=(0, dy), textcoords="offset points",
                ha="center", va="top", fontsize=7, color=INK)


def save(fig, name):
    for ext in ("pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)


def fig_calib(sel):
    grid, eps = sel["flip_grid_on_C"], sel["grid"]
    keys = sorted(grid[str(eps[0])].keys())
    xs = range(len(eps))
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.85), gridspec_kw={"wspace": 0.38})
    for att, c, m, name in (("enc", NAVY, "o", "A-enc"), ("e2e", RED, "^", "A-e2e")):
        ks = [k for k in keys if k.startswith(att)]
        for k in ks:
            a.plot(xs, [grid[str(e)][k] for e in eps], color=c, lw=0.5, alpha=0.22)
        mean = [sum(grid[str(e)][k] for k in ks) / len(ks) for e in eps]
        a.plot(xs, mean, color=c, lw=1.3, marker=m, ms=3.2, mec="white", mew=0.4, label=f"{name} (mean of 12 pairs)")
    a.axhline(0.10, color=INK2, lw=0.6, ls=(0, (3, 2)))
    a.axvspan(len(eps) - 1.4, len(eps) - 0.6, color=SHADE, zorder=0)
    a.text(0.05, 0.112, "0.10", color=INK2, fontsize=5.8)
    a.set_xticks(list(xs))
    a.set_xticklabels([str(e) for e in eps])
    a.set_xlim(-0.4, len(eps) - 0.6)
    a.set_xlabel(r"budget $\epsilon$ ($\times$1/255)")
    a.set_ylabel("mean flip rate on C")
    box(a)
    sublabel(a, "(a) flip rate per pair", dy=-22)
    share = [sum(1 for k in keys if grid[str(e)][k] >= 0.10) / len(keys) for e in eps]
    b.axvspan(len(eps) - 1.5, len(eps) - 0.5, color=SHADE, zorder=0)
    b.bar(xs, share, color="#8fb0dc", edgecolor=NAVY, lw=0.6, width=0.6)
    for i, v in enumerate(share):
        b.text(i, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=5.6, rotation=90, color=INK)
    b.axhline(0.75, color=RED, lw=0.7, ls=(0, (3, 2)))
    b.text(-0.35, 0.785, "required 0.75", color=RED, fontsize=5.8)
    b.set_xticks(list(xs))
    b.set_xticklabels([str(e) for e in eps])
    b.set_ylim(0, 1)
    b.set_xlim(-0.6, len(eps) - 0.5)
    b.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    b.set_xlabel(r"budget $\epsilon$ ($\times$1/255)")
    b.set_ylabel(r"share of pairs with flip $\geq$ 0.10")
    box(b, "y")
    sublabel(b, r"(b) budget rule ($\epsilon^\ast$ shaded)", dy=-22)
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.07), handlelength=1.6)
    save(fig, "calib")


def fig_n1(e):
    keys = list(e["pairs"].keys())
    rows = {"enc": [k for k in keys if k.startswith("enc")], "e2e": [k for k in keys if k.startswith("e2e")]}
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.55), sharex=True,
                             gridspec_kw={"wspace": 0.05, "hspace": 0.06})
    for r, (att, ks) in enumerate(rows.items()):
        for c, f in enumerate(FAM):
            ax = axes[r, c]
            for y, k in enumerate(ks):
                if e["pairs"][k].get("flag_unreliable"):
                    ax.axhspan(y - 0.5, y + 0.5, color=SHADE, lw=0, zorder=0)
                res = e["pairs"][k]["N1"].get(f)
                if res is None:
                    continue
                col, m, _ = VSTYLE[res["verdict"]]
                ax.plot(res["ci95"], [y, y], color=col, lw=1.0, solid_capstyle="butt", zorder=2)
                ax.plot(res["g"], y, marker=m, ms=3.6, color=col, mec="white", mew=0.4, zorder=3)
                g = 0.0 if abs(res["g"]) < 0.005 else res["g"]
                ax.text(res["ci95"][1] + 0.012, y, (f"{g:+.2f}" if g else "0.00"), va="center", fontsize=4.9, color=INK2)
            ax.axvline(0, color=INK2, lw=0.6)
            ax.axvline(e["delta"], color=RED, lw=0.6, ls=(0, (3, 2)))
            ax.set_ylim(len(ks) - 0.5, -0.5)
            ax.set_xlim(-0.37, 0.56)
            ax.set_yticks(range(len(ks)))
            ax.set_yticklabels([label(k) + (r"$^\dagger$" if e["pairs"][k].get("flag_unreliable") else "") for k in ks]
                               if c == 0 else [])
            ax.tick_params(axis="y", length=0)
            box(ax, "x")
            if r == 0:
                strip_top(ax, FAM[f], h=0.07)
            if c == 2:
                strip_right(ax, att.replace("enc", "A-enc").replace("e2e", "A-e2e"), w=0.05)
            if r == 1:
                ax.set_xlabel(r"gain $g$ with 95% CI")
    hs = [Line2D([], [], color=c, marker=m, lw=1.0, ms=3.6, mec="white", label=l) for c, m, l in VSTYLE.values()]
    hs.append(Rectangle((0, 0), 1, 1, color=SHADE, label=r"flagged by N3 ($\dagger$)"))
    fig.legend(handles=hs, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.55, 0.985))
    save(fig, "n1_forest")


def fig_d1(e):
    tg = ("llava", "instructblip", "blip2opt", "blip2t5", "minigptv2", "qwen2vl")
    src = [("enc", "eva_vit_g_blip2opt"), ("enc", "clip_vit_l_llava"), ("enc", "qwen2vl_vit"),
           ("e2e", "blip2opt"), ("e2e", "llava"), ("e2e", "qwen2vl")]
    cmap = LinearSegmentedColormap.from_list("ylorrd", ["#fffaf0", "#fde0b2", "#f9a35a", "#e2493b", "#a8231b"])
    vmax = max(v["mean_flip"] for v in e["D1"].values())
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.55), gridspec_kw={"wspace": 0.06})
    for ax, eps, tag in zip(axes, (e["eps_star"], 4), ("(a)", "(b)")):
        for i, (a, s) in enumerate(src):
            for j, t in enumerate(tg):
                v = e["D1"].get(f"{a}:{s}->{t}@{eps}")
                if v is None:
                    continue
                x = v["mean_flip"]
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=cmap(x / vmax), edgecolor="white", lw=0.8))
                ax.text(j, i, f"{x:.3f}", ha="center", va="center", fontsize=5.8,
                        color="white" if x / vmax > 0.6 else INK)
                if v["same_tower"]:
                    ax.add_patch(Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, fill=False, ec=NAVY, lw=1.3))
        ax.axhline(2.5, color=FRAME, lw=0.8)
        ax.set_xlim(-0.5, len(tg) - 0.5)
        ax.set_ylim(len(src) - 0.5, -0.5)
        ax.set_xticks(range(len(tg)))
        ax.set_xticklabels([SHORT[t] for t in tg], rotation=30, ha="right")
        ax.set_yticks(range(len(src)))
        ax.set_yticklabels([f"{a} {SHORT[s]}" for a, s in src] if ax is axes[0] else [])
        ax.tick_params(length=0)
        box(ax, None)
        strip_top(ax, rf"$\epsilon$ = {eps}/255", h=0.09)
        sublabel(ax, f"{tag} mean flip rate at $\\epsilon$ = {eps}/255", dy=-40)
    axes[0].set_ylabel("source")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax))
    cb = fig.colorbar(sm, ax=axes, fraction=0.022, pad=0.012)
    cb.set_label("mean flip rate", fontsize=6.5)
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(labelsize=5.8, length=2)
    fig.legend(handles=[Rectangle((0, 0), 1, 1, fill=False, ec=NAVY, lw=1.3, label="source and target share an encoder")],
               loc="upper center", frameon=False, bbox_to_anchor=(0.45, 1.08))
    save(fig, "d1_heatmap")


def fig_reliability(e):
    enc = [k for k in e["pairs"] if k.startswith("enc")]
    e2e = [k for k in e["pairs"] if k.startswith("e2e")]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.16, 2.75), gridspec_kw={"wspace": 0.08, "width_ratios": [1, 1, 1]})
    a.axvspan(-0.20, 0.20, color="#dfe8f5", lw=0, zorder=0)
    for i, k in enumerate(enc):
        r = e["pairs"][k]["N2"]
        col, m = (NAVY, "o") if r["supported"] else (RED, "D")
        a.plot(r["ci95"], [i, i], color=col, lw=1.0)
        a.plot(r["rho"], i, m, color=col, ms=3.6, mec="white", mew=0.4)
        a.text(r["ci95"][1] + 0.015, i, f"{r['rho']:.2f}", va="center", fontsize=4.9, color=INK2)
    a.axvline(0, color=INK2, lw=0.6)
    a.set_xlim(-0.25, 0.56)
    a.set_yticks(range(len(enc)))
    a.set_yticklabels([label(k) for k in enc])
    a.set_xlabel(r"$\rho_S$(target drift, flip rate)")
    sublabel(a, "(a) N2, A-enc", dy=-28)
    for ax, ks, tag in ((b, enc, "(b) N3, A-enc"), (c, e2e, "(c) N3, A-e2e")):
        for i, k in enumerate(ks):
            p = e["pairs"][k]
            if p.get("flag_unreliable"):
                ax.axhspan(i - 0.5, i + 0.5, color=SHADE, lw=0, zorder=0)
            sh, sd = p.get("N3_split_half"), p.get("N3_seed")
            if sd:
                ax.plot([sh["r"], sd["rho"]], [i, i], color="#c9c9c9", lw=1.6, zorder=1)
                ax.plot(sd["rho"], i, "o", color=NAVY, ms=3.8, mec="white", mew=0.4, zorder=3)
                ax.text(sd["rho"], i - 0.32, f"{sd['rho']:.2f}", ha="center", fontsize=4.7, color=NAVY)
            ax.plot(sh["ci95"], [i, i], color=RED, lw=0.6, alpha=0.6, zorder=2)
            ax.plot(sh["r"], i, "^", color=RED, ms=3.8, mec="white", mew=0.4, zorder=3)
            ax.text(sh["r"], i - 0.32, f"{sh['r']:.2f}", ha="center", fontsize=4.7, color=RED)
        ax.axvline(0.30, color=INK2, lw=0.6, ls=(0, (3, 2)))
        ax.set_xlim(-0.08, 0.85)
        ax.set_yticks(range(len(ks)))
        ax.set_xlabel("reliability coefficient")
        sublabel(ax, tag, dy=-28)
    b.set_yticklabels([])
    c.set_yticks(range(len(e2e)))
    c.set_yticklabels([label(k) + r"$^\dagger$" * bool(e["pairs"][k].get("flag_unreliable")) for k in e2e])
    c.yaxis.tick_right()
    for ax, n in ((a, len(enc)), (b, len(enc)), (c, len(e2e))):
        ax.set_ylim(n - 0.5, -0.8)
        ax.tick_params(axis="y", length=0)
        box(ax, "x")
    c.text(0.31, -0.45, "0.30", color=INK2, fontsize=5.5)
    hs = [Line2D([], [], color=NAVY, marker="o", lw=0, ms=3.8, mec="white", label="N2 inside (-0.2, 0.2) / seed retest"),
          Line2D([], [], color=RED, marker="D", lw=0, ms=3.6, mec="white", label="N2 outside"),
          Line2D([], [], color=RED, marker="^", lw=0, ms=3.8, mec="white", label="split-half"),
          Rectangle((0, 0), 1, 1, color=SHADE, label=r"flagged ($\dagger$)")]
    fig.legend(handles=hs, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    save(fig, "reliability")


def fig_rsvqa(e):
    fams = ("F1", "F3", "F4")
    cols = {"F1": NAVY, "F3": RED, "F4": ORANGE}
    enc = [k for k in e["pairs"] if k.startswith("enc") and k in e["secondary_rsvqa_lr"]]
    data = {"EarthVQA": {f: [e["pairs"][k]["N1"][f]["g"] for k in enc if f in e["pairs"][k]["N1"]] for f in fams},
            "RSVQA-LR": {f: [e["secondary_rsvqa_lr"][k]["N1"][f]["g"] for k in enc
                             if f in e["secondary_rsvqa_lr"][k].get("N1", {})] for f in fams}}
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.0), sharey=True, gridspec_kw={"wspace": 0.06})
    jit = [((i * 0.6180339) % 1 - 0.5) * 0.42 for i in range(len(enc))]
    for ax, (ds, d), tag in zip(axes, data.items(), ("(a)", "(b)")):
        ax.axhline(0, color=INK2, lw=0.6)
        ax.axhline(e["delta"], color=RED, lw=0.6, ls=(0, (3, 2)))
        for x, f in enumerate(fams):
            v = d[f]
            ax.scatter([x + jit[i] for i in range(len(v))], v, s=9, color=cols[f], alpha=0.55, edgecolors="white",
                       linewidths=0.3, zorder=2)
            mu = sum(v) / len(v)
            ax.plot([x - 0.32, x + 0.32], [mu, mu], color=cols[f], lw=1.8, zorder=3)
            ax.text(x, mu + 0.035, "0.00" if abs(mu) < 0.005 else f"{mu:+.2f}", ha="center", va="bottom", fontsize=5.6,
                    color=INK, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=4)
        ax.set_xticks(range(len(fams)))
        ax.set_xticklabels(fams)
        ax.set_xlim(-0.75, len(fams) - 0.45)
        box(ax, "y")
        strip_top(ax, ds, h=0.09)
        sublabel(ax, f"{tag} {ds}, 12 A-enc pairs", dy=-14)
    axes[0].set_ylabel(r"gain $g$")
    axes[0].text(-0.68, e["delta"] + 0.012, r"$\delta$", color=RED, fontsize=6.2, ha="left")
    save(fig, "rsvqa_scatter")


def fig_precision(s):
    blocks = [("llava_fp16_vs_llava", "LLaVA"), ("blip2opt_nf4_vs_blip2opt", "BLIP-2 OPT")]
    names = {"llava_fp16_vs_llava": ("NF4 (deployed)", "fp16"), "blip2opt_nf4_vs_blip2opt": ("fp16 (deployed)", "NF4")}
    srcs = ("EVA", "CLIP", "QwenViT")
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 2.5), sharex=True, gridspec_kw={"hspace": 0.12})
    for ax, (key, title) in zip(axes, blocks):
        blk = s["precision"][key]
        for i, src in enumerate(srcs):
            r = blk[src]
            x0, x1 = r["flip_base"]["mean"], r["flip_variant"]["mean"]
            ax.plot([x0, x1], [i, i], color="#c9c9c9", lw=2.2, solid_capstyle="round", zorder=1)
            ax.plot(x0, i, "o", color=NAVY, ms=4.6, mec="white", mew=0.5, zorder=2)
            ax.plot(x1, i, "o", color=RED, ms=4.6, mec="white", mew=0.5, zorder=2)
            lo, hi = (x0, x1) if x0 <= x1 else (x1, x0)
            ax.text(x0, i - 0.36, f"{x0:.3f}", ha="center", fontsize=5.2, color=NAVY)
            ax.text(x1, i + 0.5, f"{x1:.3f}", ha="center", fontsize=5.2, color=RED)
            ax.text(0.985, i, rf"$\rho_S$ = {r['rank_corr']['rho']:.2f}", transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=5.6, color=INK2)
        ax.set_yticks(range(len(srcs)))
        ax.set_yticklabels(srcs)
        ax.set_ylim(len(srcs) - 0.35, -0.7)
        ax.set_xlim(0, 0.64)
        ax.tick_params(axis="y", length=0)
        box(ax, "x")
        strip_right(ax, title, w=0.05)
        ax.text(0.985, -0.5, f"clean agreement {blk['clean_answer_agreement']:.3f}", ha="right", va="center", fontsize=5.6,
                color=INK2, transform=ax.get_yaxis_transform())
    axes[1].set_xlabel(r"mean flip rate (A-enc, $\epsilon^\ast$, 200 images)")
    fig.legend(handles=[Line2D([], [], color=NAVY, marker="o", ls="none", ms=4.6, mec="white", label="deployed precision"),
                        Line2D([], [], color=RED, marker="o", ls="none", ms=4.6, mec="white", label="alternative precision")],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    save(fig, "precision")


def main():
    for p in (EPH, SEL, SEC):
        if not p.exists():
            sys.exit(f"missing {p}; nothing written")
    e, sel, s = (json.loads(p.read_text()) for p in (EPH, SEL, SEC))
    OUT.mkdir(parents=True, exist_ok=True)
    fig_calib(sel)
    fig_n1(e)
    fig_d1(e)
    fig_reliability(e)
    fig_rsvqa(e)
    fig_precision(s)
    (OUT / "PROVENANCE.txt").write_text("generated by scripts/make_figures.py from\n" + "".join(
        f"{p.relative_to(ROOT)} sha256={hashlib.sha256(p.read_bytes()).hexdigest()}\n" for p in (EPH, SEL, SEC)))
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))


if __name__ == "__main__":
    main()
