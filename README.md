# Target-fragility screening (TFS)

Paper and code for **"Target-fragility screening: anticipating which answers a transferred adversarial attack will flip
in remote sensing visual question answering"** (manuscript submitted to *Expert Systems with Applications*).

TFS screens remote sensing images for answers that a transferred adversarial perturbation is likely to flip. It is
calibrated and frozen on calibration images (Step 1) and then applied, unchanged, to held-out images (Step 2).

## Contents

| Folder | What it holds |
|---|---|
| `paper_eswa/` | LaTeX source of the manuscript (`main.tex`), supplement (`supplement.tex`), figures, tables and the built PDFs; `zh/` is the Chinese version (`main_中文版.pdf`) |
| `src/` | Data loading, attacks (PGD), feature estimators, model wrappers and statistics |
| `scripts/` | Experiment pipelines (calibration phase, evaluation phase), analysis and figure/table generation; `scripts/rev/` builds the revised paper |
| `configs/` | Frozen pre-registration settings (`preregistration.yaml`) |
| `tests/` | Checks of the pipeline components |
| `docs/` | Data and model audit notes |
| `RUN_README.md` | Step-by-step instructions to rerun the experiments |

Datasets (EarthVQA, RSVQA-LR) and model weights are not included; obtain them from their original sources.

## Building the paper

```bash
cd paper_eswa
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

The Chinese version is built with XeLaTeX from `paper_eswa/zh/main_zh.tex`.
