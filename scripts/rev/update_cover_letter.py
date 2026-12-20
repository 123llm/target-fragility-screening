"""Update paper_jrs/cover_letter.docx for the third revision (score names MS/NP, frozen vs. post hoc results, no
AI-statement placeholder) by replacing the text of single-run paragraphs; export the PDF with Word (Windows).
  python scripts/rev/update_cover_letter.py <cover_letter.docx> [extra sentence for the evaluation bullet]
"""
import sys
from pathlib import Path

import docx

p = Path(sys.argv[1])
extra = sys.argv[2] if len(sys.argv) > 2 else ""
d = docx.Document(str(p))
P = d.paragraphs
TEXT = {
    3: "We propose target-fragility screening (TFS), which ranks the question–image pairs of a deployed model by transfer "
       "risk before any attack, using only that model: a margin score (MS) from its clean decision margins and a "
       "noise-probe score (NP) from its flip rate under random sign noise, with settings selected on calibration images "
       "and frozen by hash. On yes/no questions about 0.3-m urban and rural scenes of EarthVQA, with six vision-language "
       "models from three vision-encoder families under encoder-level and end-to-end transfer attacks, MS and NP "
       "outperform the best of six trivial baselines in 11 and 13 of 24 cross-encoder pairs in a comparison frozen before "
       "evaluation, whereas spectral summaries of the attacker’s encoder do so in none; with the answer polarity added as "
       "a baseline, 9 and 9 pairs remain. Our key contributions are:",
    5: "• An evaluation on remote sensing imagery that separates the frozen comparison on EarthVQA from post hoc tests: "
       "geographically separated Sentinel-2 tiles of RSVQA-LR, a 4/255 budget, a label-free version, held-out models "
       "including the remote sensing models EarthDial and VHM (MS superior in 19 of 24 pairs)" + extra + ", same-encoder "
       "pairs, question-level trivial baselines and review budgets (reviewing 20% of the answers captures 54% of the "
       "transferred flips).",
    6: "• An analysis of the remote sensing conditions of the risk (urban and rural scenes, land-cover composition, "
       "question types, ground sampling distance) and of its mechanism, showing that TFS captures the "
       "structure-independent fragility of the deployed model (a median of 65% of the cross-encoder flips) and misses the "
       "adversarial alignment that dominates within encoder families and under transfer-enhanced attacks.",
}
for i, t in TEXT.items():
    runs = P[i].runs
    runs[0].text = t
    for r in runs[1:]:
        r.text = ""
# declarations: drop the AI-statement placeholder (the paper-writing rules exclude an AI statement)
for r in P[17].runs:
    if r.text.startswith("[AUTHORS"):
        r.text = ""
P[17].runs[0].text = P[17].runs[0].text.rstrip()
d.save(str(p))
print("saved", p)
