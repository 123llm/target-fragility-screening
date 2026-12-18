"""S6 unit tests: data adapters (all five datasets), frozen splits, parsers.

Usage: python tests/test_data_and_parsers.py   (prints PASS/FAIL per check, exit 1 on any failure)
All dataset access is read-only. Expected numbers are the S1/S5 measurements.
"""
import sys
import traceback
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import earthvqa as ev  # noqa: E402
from data import others as ot  # noqa: E402
from data import rsvqa_lr as lr  # noqa: E402
from eval import parsers as ps  # noqa: E402

CHECKS = []


def check(fn):
    CHECKS.append(fn)
    return fn


@check
def parsers_yesno_and_types():
    assert ps.parse_yn("Yes.") == "Yes" and ps.parse_yn(" no, there is not") == "No"
    assert ps.parse_yn("I think yes") == "INVALID" and ps.parse_yn("") == "INVALID" and ps.parse_yn("1") == "INVALID"
    assert ps.parse_rural_urban("Urban area") == "Urban" and ps.parse_rural_urban("city") == "INVALID"
    assert ps.parse_integer("There are 3 ponds") == "3" and ps.parse_integer("none") == "INVALID"
    assert ps.parse_area_interval("about 10% - 20%.") == "10%-20%" and ps.parse_area_interval("10") == "INVALID"
    assert ps.parse_area_interval("10-20%") == "10%-20%" and ps.parse_area_interval("10-20") == "INVALID"


@check
def parsers_mcq_and_boxes():
    assert ps.parse_mcq("C.", 4) == "C" and ps.parse_mcq("(B) Park", 4) == "B" and ps.parse_mcq("Answer: D", 4) == "D"
    assert ps.parse_mcq("D", 3) == "INVALID" and ps.parse_mcq("forest", 4) == "INVALID"
    b = ps.parse_box_qwen2vl("<|box_start|>(100,200),(500,600)<|box_end|>", 800, 800)
    assert b == [80.0, 160.0, 400.0, 480.0]
    assert ps.parse_box_minigptv2("{<10><20><50><60>}", 800, 800) == [80.0, 160.0, 400.0, 480.0]
    assert ps.parse_box_qwen2vl("no box", 800, 800) is None
    assert abs(ps.iou([0, 0, 2, 2], [1, 1, 3, 3]) - 1 / 7) < 1e-12 and ps.iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0.0


@check
def earthvqa_split_and_questions():
    d = ev.load_s4_split()
    assert len(d["C"]) == 300 and len(d["E"]) == 1069
    assert ev.image_set("E_sub300") == d["E"][:300] and ev.image_set("C_sub150") == d["C"][:150]
    name = d["E"][0]
    des, eva = ev.questions(name, "design"), ev.questions(name, "evaluation")
    assert des and eva and not {q["qid"] for q in des} & {q["qid"] for q in eva}
    assert all(q["Answer"] in ("Yes", "No") for q in des + eva)
    assert Counter(ev.urban_rural(n) for n in d["E"]) == Counter({"rural": 643, "urban": 426})


@check
def earthvqa_test_has_no_answers():
    try:
        qa = ev.load_qa("Test")
    except ValueError:
        raise AssertionError("Test guard raised although answers should be empty")
    assert all(q["Answer"] == "" for v in qa.values() for q in v)


@check
def rsvqa_lr_records_geometry_split():
    recs = lr.records()
    assert len(recs) == 772 and Counter(r["split"] for r in recs.values()) == Counter(train=572, val=100, test=100)
    for i in (0, 1, 2, 365, 771):
        lr.footprint(i)                      # asserts EPSG 3857 and (left, BOTTOM) corner rule
    s = lr.load_split()
    assert len(s["C"]) == 118 and len(s["E"]) == 654 and s["buffer_km"] == 5.0
    comp = lr.geo_components()
    assert len(set(comp.values())) == 110
    assert not {comp[i] for i in s["C"]} & {comp[i] for i in s["E"]}, "a component straddles C and E"


@check
def rsvqa_lr_questions():
    q = lr.all_questions()
    assert sum(len(v) for v in q.values()) == 77232
    ev20 = lr.evaluation_questions(0)
    assert len(ev20) == 20 and all(x["kind"] == "yesno" for x in ev20)
    assert ev20 == lr.evaluation_questions(0)
    assert all(len(lr.evaluation_questions(i)) == 20 for i in list(q)[:50])
    img = lr.load_image(0)
    assert img.shape == (256, 256, 3)


@check
def lhrs():
    items = ot.lhrs_items()
    assert len(items) == 690 and len({i["image"] for i in items}) == 108
    assert Counter(len(i["choices"]) for i in items) == Counter({4: 480, 2: 158, 3: 52})
    fmts = Counter(ot.magic_format(ot.LHRS / "imgs_png" / f) for f in sorted({i["image"] for i in items}))
    assert fmts == Counter(png=89, jpeg=19), fmts
    assert ot.lhrs_image("082.PNG").ndim == 3


@check
def rsicd():
    items = ot.rsicd_items()
    assert len(items) == 10921 and Counter(x["split"] for x in items)["test"] == 1093
    s = ot.rsicd_supplement()
    assert len(s) == 300 and len({x["image"] for x in s}) == 300 and all(len(x["refs"]) == 5 for x in s)
    assert s == ot.rsicd_supplement()


@check
def dior():
    objs = ot.dior_objects()
    assert len(objs) == 38320 and all(o["text"] for o in objs)
    splits = {k: ot.dior_split(k) for k in ("train", "val", "test")}
    assert [len(v) for v in splits.values()] == [26991, 3829, 7500]
    allidx = sum(splits.values(), [])
    assert len(set(allidx)) == len(allidx) == 38320 and min(allidx) == 0 and max(allidx) == 38319
    s = ot.dior_supplement()
    assert len(s) == 300 and len({o["image"] for o in s}) == 300 and s == ot.dior_supplement()
    assert all(0 <= o["box"][0] < o["box"][2] <= o["width"] and 0 <= o["box"][1] < o["box"][3] <= o["height"] for o in s)


def main():
    fails = 0
    for fn in CHECKS:
        try:
            fn()
            print("PASS", fn.__name__)
        except Exception:
            fails += 1
            print("FAIL", fn.__name__)
            traceback.print_exc(limit=3)
    print(f"{len(CHECKS) - fails}/{len(CHECKS)} checks passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
