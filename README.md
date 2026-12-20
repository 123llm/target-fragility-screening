# Target-fragility screening (TFS)

Paper, supplement, code, decision log and result files for **"Which answers will a transferred adversarial attack flip?
Target-fragility screening for vision-language question answering on remote sensing imagery"** (manuscript submitted
to the *Journal of Remote Sensing*).

TFS ranks the question–image pairs of a deployed vision-language model by transfer risk before any attack, from that
model alone: a margin score (MS) from its clean decision margins and a noise-probe score (NP) from its flip rate under
random sign noise. All settings are selected on calibration images and frozen by hash (Step 1) and then applied,
unchanged, to the evaluation images (Step 2).

## Contents

| Folder | What it holds |
|---|---|
| `paper_jrs/` | LaTeX source of the manuscript (`main.tex`, `sections/`) and of the separate supplement (`supplement.tex`, `supp/`), figures (SVG sources and PDFs), generated tables and number macros, the built PDFs and the cover letter; `zh/` is the Chinese reading copy (`main_中文版.pdf`) |
| `src/` | Data loading, attacks (PGD), feature estimators, model wrappers and statistics |
| `scripts/` | Experiment pipelines (calibration and evaluation phases); `scripts/rev/` holds the revision analyses (held-out targets, polarity and question-level baselines, ground sampling distance, RSVQA-LR targets) and builds every table, figure and macro of the paper |
| `configs/` | Frozen pre-registration settings (`preregistration.yaml`) |
| `decision_log/` | Dated log of every design decision, including the frozen protocol and its hash |
| `data_derived/` | Image splits of EarthVQA and RSVQA-LR and SHA-256 manifest of the datasets used |
| `results/` | Per-image and per-question result files (`S4C`, `S9`, `S10`, `R1`) from which all numbers of the paper are computed |
| `tests/` | Checks of the pipeline components |
| `docs/` | Data and model audit notes |
| `RUN_README.md` | Step-by-step instructions to rerun the experiments |
| `SHA256SUMS.txt` | SHA-256 checksums of the released files |

Datasets (EarthVQA, RSVQA-LR) and model weights are not included; obtain them from their original sources and check
them against `data_derived/manifests/datasets_sha256.json`. Only the N1–N3 tests at 16/255 with the six frozen targets
are frozen claims; all other analyses are post hoc (see `decision_log/DECISIONS.md`).

## Building the paper

```bash
cd paper_jrs
pdflatex supplement && pdflatex main
bibtex supplement && bibtex main
pdflatex supplement && pdflatex main && pdflatex main
```

The main text and the supplement cross-reference each other through `xr-hyper`, so both are built together. The
Chinese copy is built with XeLaTeX from `paper_jrs/zh/main_zh.tex` after the English build.
The previous version of the manuscript (prepared for *Expert Systems with Applications*) is in commit `5302342`.
