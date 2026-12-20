"""Data figures of the ESWA manuscript in the house style of the paper-writing skill.

Runs the unchanged plotting code of scripts/make_figures.py (frozen figures n1_forest, d1_heatmap) and
scripts/rev/make_eswa.py (post hoc figures decomposition, controls) with
  * Times New Roman for text and STIX for mathematics (all data figures in one font),
  * every text at least 6 pt at its printed size (the PDF is scaled to the width it is printed at),
  * the method names of the manuscript (TFS margin score F3, TFS noise-probe score F4),
and draws the introduction figure fig_intro_data from the generated tables n1.tex, rsvqa.tex and internvl.tex.
The data and the drawing code are those of the original figures; only fonts, minimum sizes and labels change.

Usage (WSL):  python scripts/rev/make_eswa_figs.py [--lang en|zh]
"""
import csv
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.figure  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.text  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PE = ROOT / "paper_eswa"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))

TEXTWIDTH_IN = 6.30          # elsarticle preprint, A4 with 2.5 cm margins
MIN_PT = 6.0
# printed width of each figure (inches)
PRINTED = {"n1_forest": TEXTWIDTH_IN, "d1_heatmap": TEXTWIDTH_IN, "decomposition": TEXTWIDTH_IN,
           "controls": TEXTWIDTH_IN, "fig_intro_data": 0.62 * TEXTWIDTH_IN}

LATIN = ["Times New Roman", "Nimbus Roman", "DejaVu Serif"]
FONT = {"font.family": "serif", "font.serif": LATIN, "font.sans-serif": LATIN, "mathtext.fontset": "stix"}
_rc_update = matplotlib.RcParams.update


def _rc_update_times(self, *a, **k):
    _rc_update(self, *a, **k)
    for key, val in FONT.items():
        dict.__setitem__(self, key, val)


matplotlib.RcParams.update = _rc_update_times
plt.rcParams.update({})

# English label changes (method names of the manuscript)
RENAME = {
    "F3 target margin": "F3 TFS margin score",
    "F4 random sensitivity": "F4 TFS noise-probe score",
    "F1 source spectral": "F1 source spectral (rival)",
    "(c) what noise sensitivity predicts": "(c) what the noise-probe score tracks",
}
_set_text = matplotlib.text.Text.set_text


def set_text(self, s):
    if isinstance(s, str) and s in RENAME:
        s = RENAME[s]
    return _set_text(self, s)


matplotlib.text.Text.set_text = set_text

_savefig = matplotlib.figure.Figure.savefig


def savefig(self, fname, *a, **k):
    name = Path(str(fname)).stem
    width = self.get_size_inches()[0]
    scale = PRINTED.get(name, TEXTWIDTH_IN) / width
    floor = MIN_PT / scale + 1e-6
    for t in self.findobj(matplotlib.text.Text):
        if t.get_text() and t.get_fontsize() < floor:
            t.set_fontsize(floor)
    return _savefig(self, fname, *a, **k)


matplotlib.figure.Figure.savefig = savefig


# ------------------------------------------------------------------------------------------------ intro figure
def _verdicts(path, cols):
    """Verdict letter of the given cell columns for every data row of a generated table."""
    out = []
    for line in path.read_text().splitlines():
        if not line.startswith(("enc ", "e2e ")):
            continue
        cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
        row = []
        for c in cols:
            m = re.search(r"(?:\\textbf\{)?([SNI])\}?(?:\$'\$)?\s*$", cells[c])
            row.append(m.group(1) if m else "?")
        out.append(row)
    return out


def intro_counts():
    tab = PE / "tables"
    rows = []
    for setting, fname, cols, n_expect, rule in (
            ("EarthVQA", "n1.tex", (2, 3, 4), 24, "S"),
            ("RSVQA-LR", "rsvqa.tex", (3, 4, 5), 12, "S"),
            ("InternVL2.5", "internvl.tex", (5, 6, 7), 6, "S")):
        v = _verdicts(tab / fname, cols)
        assert len(v) == n_expect, (fname, len(v))
        for j, fam in enumerate(("F1", "F3", "F4")):
            k = sum(r[j] == rule for r in v)
            rows.append({"setting": setting, "family": fam, "superior": k, "pairs": n_expect})
    return rows


def fig_intro_data(out_dir, labels):
    rows = intro_counts()
    data_dir = PE / "figures" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "intro_counts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    settings = ["EarthVQA", "RSVQA-LR", "InternVL2.5"]
    fams = ["F1", "F3", "F4"]
    color = {"F1": "#6F9BC8", "F3": "#D55E00", "F4": "#E9A266"}
    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    width = 0.25
    for i, s in enumerate(settings):
        ax.axvspan(i - 0.5 * width + 0.02, i + 1.5 * width - 0.02, color="#E3F1FA", zorder=0, lw=0)
        for j, fam in enumerate(fams):
            r = next(r for r in rows if r["setting"] == s and r["family"] == fam)
            x = i + (j - 1) * width
            pct = 100.0 * r["superior"] / r["pairs"]
            ax.bar(x, pct, width * 0.92, color=color[fam], edgecolor="#1a1a1a", linewidth=0.5, zorder=3,
                   label=labels["fam"][fam] if i == 0 else None)
            ax.text(x, pct + 2.0, f"{r['superior']}/{r['pairs']}", ha="center", va="bottom", fontsize=6.4, zorder=4)
    ax.set_xticks(range(3))
    ax.set_xticklabels([labels["settings"][s] for s in settings])
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(labels["ylabel"])
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_linewidth(0.6)
        sp.set_color("#1a1a1a")
    ax.tick_params(length=2, width=0.5)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=3, fontsize=6.6,
              handlelength=1.1, columnspacing=1.0)
    fig.savefig(out_dir / "fig_intro_data.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


LABELS_EN = {"fam": {"F1": "F1 source spectral", "F3": "F3 TFS margin (ours)", "F4": "F4 TFS noise (ours)"},
             "settings": {"EarthVQA": "EarthVQA\n(24 pairs, frozen)", "RSVQA-LR": "RSVQA-LR\n(12 pairs)",
                          "InternVL2.5": "InternVL2.5\n(6 pairs, held out)"},
             "ylabel": "pairs better than best\ntrivial baseline (%)"}


def main(out_dir=PE / "figures", labels=LABELS_EN):
    out_dir.mkdir(parents=True, exist_ok=True)
    import make_figures as MF  # noqa: E402  (frozen figures)
    MF.OUT = out_dir
    e = json.loads(MF.EPH.read_text())
    MF.fig_n1(e)
    MF.fig_d1(e)
    for p in out_dir.glob("*.svg"):
        if p.stem in ("n1_forest", "d1_heatmap"):
            p.unlink()
    import make_eswa as ME  # noqa: E402  (post hoc figures)
    ME.FIG = out_dir
    ME.figures()
    fig_intro_data(out_dir, labels)
    print("written:", sorted(p.name for p in out_dir.glob("*.pdf")))


if __name__ == "__main__":
    main()
