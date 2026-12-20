"""Data figures of the JRS manuscript with the method names SSP / MS / NP (replacing F1 / F3 / F4).

Runs make_eswa_figs (unchanged drawing code of the frozen and post hoc figures, Times New Roman + STIX, 6 pt floor),
renames every F1/F3/F4 token in figure text, writes n1_forest, d1_heatmap, controls and decomposition to
paper_jrs/figures, and draws the introduction figure fig_intro_data from the generated tables jrs_main.tex and
jrs_heldout.tex (data written to paper_jrs/figures/data/intro_counts.csv).
  python scripts/rev/make_jrs_figs.py
"""
import csv
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PJ = ROOT / "paper_jrs"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))

import make_eswa_figs as EF  # noqa: E402  (applies font, size and rename patches on import)
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.text  # noqa: E402

NEW = {"F1": "SSP", "F2": "DC", "F3": "MS", "F4": "NP"}
_prev = matplotlib.text.Text.set_text


def set_text(self, s):
    if isinstance(s, str):
        s = s.replace("TFS margin score F3", "TFS margin score MS").replace("TFS noise-probe score F4",
                                                                            "TFS noise-probe score NP")
        s = re.sub(r"\bF([1-4])\b", lambda m: NEW[m.group(0)], s)
    return _prev(self, s)


matplotlib.text.Text.set_text = set_text


def counts():
    """(setting, family, superior, pairs) from the generated JRS tables."""
    main = (PJ / "tables" / "jrs_main.tex").read_text().splitlines()
    held = (PJ / "tables" / "jrs_heldout.tex").read_text().splitlines()
    rows = []
    fz = next(r for r in main if r.startswith("EarthVQA, $16/255$, frozen"))
    c = [x.strip() for x in fz.rstrip("\\ ").split("&")]
    for fam, cell in zip(("SSP", "MS", "NP"), c[2:5]):
        rows.append(("EarthVQA", fam, int(cell.split("/")[0]), 24))
    rs = next(r for r in main if r.startswith("RSVQA-LR"))
    c = [x.strip() for x in rs.rstrip("\\ ").split("&")]
    for fam, cell in zip(("SSP", "MS", "NP"), c[2:5]):
        rows.append(("RSVQA-LR", fam, int(cell.strip("$")), 12))
    hs = {"MS": 0, "NP": 0}
    n = 0
    for r in held:
        c = [x.strip() for x in r.rstrip("\\ ").split("&")]
        if len(c) == 10 and c[7][:1].isdigit():
            n += 6
            hs["MS"] += int(c[7].split("/")[0])
            hs["NP"] += int(c[8].split("/")[0])
    for fam in ("MS", "NP"):
        rows.append(("Held-out", fam, hs[fam], n))
    return rows


def fig_intro_data(out_dir, zh=False):
    rows = counts()
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "intro_counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "family", "superior", "pairs"])
        w.writerows(rows)
    n_held = next(r[3] for r in rows if r[0] == "Held-out")
    settings = [("EarthVQA", "EarthVQA\n(24 pairs, frozen)"), ("RSVQA-LR", "RSVQA-LR\n(12 pairs)"),
                ("Held-out", f"Held-out targets\n({n_held} pairs)")]
    fams = [("SSP", "SSP, source spectral"), ("MS", "TFS margin MS (ours)"), ("NP", "TFS noise NP (ours)")]
    ylab = "pairs better than best\ntrivial baseline (%)"
    if zh:
        settings = [("EarthVQA", "EarthVQA\n（24 对，冻结）"), ("RSVQA-LR", "RSVQA-LR\n（12 对）"),
                    ("Held-out", f"留出目标\n（{n_held} 对）")]
        fams = [("SSP", "SSP，源侧谱"), ("MS", "TFS 裕度 MS（本文）"), ("NP", "TFS 噪声 NP（本文）")]
        ylab = "优于最优平凡基线的\n配对比例（%）"
    color = {"SSP": "#6F9BC8", "MS": "#D55E00", "NP": "#E9A266"}
    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    width = 0.25
    for i, (s, _) in enumerate(settings):
        ax.axvspan(i - 0.5 * width + 0.02, i + 1.5 * width - 0.02, color="#E3F1FA", zorder=0, lw=0)
        for j, (fam, lab) in enumerate(fams):
            r = next((r for r in rows if r[0] == s and r[1] == fam), None)
            x = i + (j - 1) * width
            if r is None:
                ax.text(x, 2.0, "n/a", ha="center", va="bottom", fontsize=6.2, color="#555555", rotation=90)
                continue
            pct = 100.0 * r[2] / r[3]
            ax.bar(x, pct, width * 0.92, color=color[fam], edgecolor="#1a1a1a", linewidth=0.5, zorder=3,
                   label=lab if i == 0 else None)
            ax.text(x, pct + 2.0, f"{r[2]}/{r[3]}", ha="center", va="bottom", fontsize=6.4, zorder=4)
    ax.set_xticks(range(len(settings)))
    ax.set_xticklabels([s[1] for s in settings])
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(ylab)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)
        sp.set_color("#1a1a1a")
    ax.tick_params(length=2, width=0.5)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=3, fontsize=6.4,
              handlelength=1.1, columnspacing=0.9)
    fig.savefig(out_dir / "fig_intro_data.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    out = PJ / "figures"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        import make_figures as MF  # noqa: E402
        MF.OUT = tmp
        e = __import__("json").loads(MF.EPH.read_text())
        MF.fig_n1(e)
        MF.fig_d1(e)
        import make_eswa as ME  # noqa: E402
        ME.FIG = tmp
        ME.figures()
        for name in ("n1_forest", "d1_heatmap", "controls", "decomposition"):
            shutil.copy(tmp / f"{name}.pdf", out / f"{name}.pdf")
    fig_intro_data(out)
    print("written: n1_forest d1_heatmap controls decomposition fig_intro_data")


if __name__ == "__main__":
    if "--zh-intro" in sys.argv:
        import make_zh_figs_data  # noqa: F401  (SimSun for CJK text; patches on import)
        fig_intro_data(PJ / "zh" / "figures", zh=True)
        print("written: zh/figures/fig_intro_data.pdf")
    else:
        main()
