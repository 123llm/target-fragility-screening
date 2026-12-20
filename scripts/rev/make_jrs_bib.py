"""Build paper_jrs/references.bib: the ESWA references minus dropped preprints, published versions of former preprints
(Crossref metadata in paper_jrs/supp/new_refs_crossref.bib, fetched by DOI and checked against OpenAlex on 2026-12-18),
and the added journal and conference references. Internal notes are removed.

Usage:  python scripts/rev/make_jrs_bib.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "paper_eswa" / "references.bib"
NEW = ROOT / "paper_jrs" / "supp" / "new_refs_crossref.bib"
OUT = ROOT / "paper_jrs" / "references.bib"

DROP = {"Tramer2017Space", "Kurakin2017Scale", "Kurakin2017Physical", "Wang2021Admix", "Wu2020ATA",
        "Wu2018VarianceReduced", "Zhang2024BagOfTricks", "Beyer2025FastProxies", "Cox2025QuantifyingRisk",
        "Zhang2026GDA", "Zhang2026TokenCompression", "Zhao2024UniversalPerturbations"}
# old key -> key of the published version in new_refs_crossref.bib (the old key is kept in the text)
REPLACE = {"Zhang2024AnyAttack": "Zhang2025AnyAttack", "Yu2023ReliableEval": "Yu2025ReliableEval",
           "Klause2025NetworkSimilarity": "Klause2025NetworkSimilarity", "Li2024LHRSBotNova": "Li2025LHRSBotNova",
           "Wang2024InstructTA": "Wang2026InstructTA", "Malik2026Investigating": "Malik2026Investigating"}

# DOIs (and pages) of older entries found on Crossref by exact title match, 2026-12-18
DOIS = {"Dong2018MIFGSM": ["10.1109/cvpr.2018.00957", "9185-9193"], "Xie2019DIFGSM": ["10.1109/cvpr.2019.00284", "2725-2734"], "Dong2019TIFGSM": ["10.1109/cvpr.2019.00444", "4307-4316"], "Wang2021VMI": ["10.1109/cvpr46437.2021.00196", "1924-1933"], "Wang2023BPA": ["10.52202/075280-0092", "1905-1922"], "Mao2022TransferAttacksRevisited": ["10.1109/sp46214.2022.9833783", "1423-1439"], "Zhang2025DISCO": ["10.1609/aaai.v39i21.34414", "22560-22568"], "Zhao2023AttackVLM": ["10.52202/075280-2355", "54111-54138"], "Schlarmann2023AdversarialMM": ["10.1109/iccvw60793.2023.00395", "3679-3687"], "Gao2024BreakVisualPerception": ["10.1145/3664647.3680779", "1072-1081"], "Muhtar2024LHRSBot": ["10.1007/978-3-031-72904-1_26", "440-457"], "Hu2023GeoChat": ["10.1109/cvpr52733.2024.02629", "27831-27840"], "Wang2024EarthVQA": ["10.1609/aaai.v38i6.28357", "5481-5489"], "Lobry2020RSVQA": ["10.1109/tgrs.2020.2988782", "8555-8566"], "Lobry2021RSVQABEN": ["10.1109/igarss47720.2021.9553307", "1218-1221"], "Liu2024LLaVA15": ["10.1109/cvpr52733.2024.02484", "26286-26296"], "Dai2023InstructBLIP": ["10.52202/075280-2142", "49250-49267"], "Lu2018RSICD": ["10.1109/tgrs.2017.2776321", "2183-2195"]}


MANUAL = r"""
@inproceedings{Mei2025VEAttack,
  author = {Mei, Hefei and Wang, Zirui and You, Shen and Dong, Minjing and Xu, Chang},
  title = {{VEAttack}: Downstream-agnostic Vision Encoder Attack against Large Vision Language Models},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2026}
}
@inproceedings{Mei2026PAAttack,
  author = {Mei, Hefei and Wang, Zirui and Xu, Chang and Guo, Jianyuan and Dong, Minjing},
  title = {{PA-Attack}: Guiding Gray-Box Attacks on {LVLM} Vision Encoders with Prototypes and Attention},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year = {2026},
  pages = {15679--15688}
}
@misc{Bai2025Qwen25VL,
  author = {Bai, Shuai and Chen, Keqin and Liu, Xuejing and Wang, Jialin and Ge, Wenbin and Song, Sibo and Dang, Kai and Wang, Peng and Wang, Shijie and Tang, Jun and Zhong, Humen and Zhu, Yuanzhi and Yang, Mingkun and Li, Zhaohai and Wan, Jianqiang and Wang, Pengfei and Ding, Wei and Fu, Zheren and Xu, Yiheng and Ye, Jiabo and Zhang, Xi and Xie, Tianbao and Cheng, Zesen and Zhang, Hang and Yang, Zhibo and Xu, Haiyang and Lin, Junyang},
  title = {{Qwen2.5-VL} Technical Report},
  howpublished = {arXiv preprint arXiv:2502.13923},
  year = {2025}
}
@inproceedings{Hendrycks2017Baseline,
  author = {Hendrycks, Dan and Gimpel, Kevin},
  title = {A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2017}
}
@inproceedings{Guo2017Calibration,
  author = {Guo, Chuan and Pleiss, Geoff and Sun, Yu and Weinberger, Kilian Q.},
  title = {On Calibration of Modern Neural Networks},
  booktitle = {Proceedings of the 34th International Conference on Machine Learning (ICML)},
  series = {PMLR},
  volume = {70},
  pages = {1321--1330},
  year = {2017}
}
@inproceedings{Geifman2017Selective,
  author = {Geifman, Yonatan and El-Yaniv, Ran},
  title = {Selective Classification for Deep Neural Networks},
  booktitle = {Advances in Neural Information Processing Systems 30 (NeurIPS)},
  pages = {4878--4887},
  year = {2017}
}
@inproceedings{Fawzi2016Robustness,
  author = {Fawzi, Alhussein and Moosavi-Dezfooli, Seyed-Mohsen and Frossard, Pascal},
  title = {Robustness of Classifiers: From Adversarial to Random Noise},
  booktitle = {Advances in Neural Information Processing Systems 29 (NeurIPS)},
  pages = {1624--1632},
  year = {2016}
}
@inproceedings{Gilmer2019Noise,
  author = {Gilmer, Justin and Ford, Nicolas and Carlini, Nicholas and Cubuk, Ekin D.},
  title = {Adversarial Examples Are a Natural Consequence of Test Error in Noise},
  booktitle = {Proceedings of the 36th International Conference on Machine Learning (ICML)},
  series = {PMLR},
  volume = {97},
  pages = {2280--2289},
  year = {2019}
}
@inproceedings{Cohen2019Smoothing,
  author = {Cohen, Jeremy and Rosenfeld, Elan and Kolter, J. Zico},
  title = {Certified Adversarial Robustness via Randomized Smoothing},
  booktitle = {Proceedings of the 36th International Conference on Machine Learning (ICML)},
  series = {PMLR},
  volume = {97},
  pages = {1310--1320},
  year = {2019}
}
@inproceedings{Hendrycks2019Corruptions,
  author = {Hendrycks, Dan and Dietterich, Thomas},
  title = {Benchmarking Neural Network Robustness to Common Corruptions and Perturbations},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2019}
}
@inproceedings{Demontis2019Why,
  author = {Demontis, Ambra and Melis, Marco and Pintor, Maura and Jagielski, Matthew and Biggio, Battista and Oprea, Alina and Nita-Rotaru, Cristina and Roli, Fabio},
  title = {Why Do Adversarial Attacks Transfer? Explaining Transferability of Evasion and Poisoning Attacks},
  booktitle = {28th USENIX Security Symposium},
  pages = {321--338},
  year = {2019}
}
"""


# formatting fixes found in the JRS review (volume/issue of RSVQA, broken hyphen, capitalisation)
FIXES = [
    ("journal = {IEEE Transactions on Geoscience and Remote Sensing},\n  year    = {2020},\n  doi = {10.1109/tgrs.2020.2988782}",
     "journal = {IEEE Transactions on Geoscience and Remote Sensing},\n  year    = {2020},\n  volume  = {58},\n  number  = {12},\n  doi = {10.1109/tgrs.2020.2988782}"),
    ("Vision- Language Dataset", "Vision-Language Dataset"),
    ("{{Instructta: instruction-tuned targeted attack for large vision-language models}}",
     "{{InstructTA}: Instruction-Tuned Targeted Attack for Large Vision-Language Models}"),
]


def entries(text):
    out = {}
    for e in re.split(r"\n(?=@)", "\n" + text):
        m = re.match(r"\s*@(\w+)\{([^,]+),", e)
        if m:
            e = e.strip()
            end = e.rfind("\n}")
            out[m.group(2).strip()] = e[:end + 2] if end > 0 else e   # drop trailing comment lines
    return out


def clean(e):
    e = re.sub(r"\n\s*internalnote\s*=\s*\{.*?\}\s*(?=,?\n)", "", e, flags=re.S)
    e = re.sub(r",(\s*\n\})", r"\1", e)
    return e


def add_doi(e, key):
    if key not in DOIS or re.search(r"\bdoi\s*=", e):
        return e
    doi, pg = DOIS[key]
    extra = f",\n  doi = {{{doi}}}"
    if pg and not re.search(r"\bpages\s*=", e):
        extra += f",\n  pages = {{{pg.replace('-', '--')}}}"
    return re.sub(r"\s*\}\s*$", extra + "\n}", e.rstrip())


def rekey(e, key):
    return re.sub(r"^@(\w+)\{[^,]+,", lambda m: f"@{m.group(1)}{{{key},", e, count=1)


def main():
    old, new, man = entries(OLD.read_text()), entries(NEW.read_text()), entries(MANUAL)
    out, seen = [], set()
    for k, e in old.items():
        if k in DROP:
            continue
        if k in man:
            e = man[k]
        elif k in REPLACE:
            e = rekey(new[REPLACE[k]], k)
        out.append(add_doi(clean(e), k)); seen.add(k)
    used_new = set(REPLACE.values())
    for k, e in new.items():
        if k not in used_new and k not in seen:
            out.append(e); seen.add(k)
    for k, e in man.items():
        if k not in seen:
            out.append(e); seen.add(k)
    text = "\n\n".join(out)
    for a, b in FIXES:
        assert a in text, a
        text = text.replace(a, b)
    OUT.write_text("% generated by scripts/rev/make_jrs_bib.py\n\n" + text + "\n")
    pre = [k for k in seen if re.search(r"arXiv", entries(OUT.read_text())[k])]
    print(len(seen), "entries;", len(pre), "preprints:", sorted(pre))


if __name__ == "__main__":
    main()
