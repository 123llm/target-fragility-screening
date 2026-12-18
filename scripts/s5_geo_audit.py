"""S5 geospatial / data audit (read-only on datasets/).

RSVQA-LR
  * merge the three split image JSONs by id (only active entries are complete)
  * per GeoTIFF: EPSG (ProjectedCSTypeGeoKey 3072), pixel scale, tiepoint -> footprint
  * assert JSON upperleft_map_x == left and JSON upperleft_map_y == BOTTOM
  * Sentinel-2 tiles from original_name, lat/lon (EPSG:3857 -> WGS84, spherical inverse)
  * original-split positive-area overlap pairs
  * buffer scan r in BUFFERS_KM (ground km = projected gap * cos(lat)): conflict graph
    (edge iff ground gap <= r; gap = 0 for touching/overlapping), components, retention
  * FREEZE RULE (written before running): r* = largest r in BUFFERS_KM whose largest
    component holds <= 50% of images AND for which a whole-component C with
    15% <= |C| <= 25% is reached by adding components in numpy default_rng(0)
    permutation order (skip a component if it would exceed 25%); if no r works ->
    fallback C = original val split, E = train + test (S4 yaml).
RSVQA-HR (metadata only, data_derived/cache/rsvqa_hr_probe; coordinates assumed EPSG:3857, unverified)
  * single-linkage clusters of image upper-left points at thresholds HR_LINK_KM
LHRS-Bench: magic-byte format census of imgs_png/.
Outputs: results/S5/geo_audit.json, data_derived/splits/S5_rsvqa_lr.json (+ sha256 printed)
"""
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
DS = Path("/home/llm123/paper/LVLM/datasets")
LR = DS / "RSVQA-LR"
HR = ROOT / "data_derived" / "cache" / "rsvqa_hr_probe"
OUT = ROOT / "results" / "S5" / "geo_audit.json"
SPLIT_OUT = ROOT / "data_derived" / "splits" / "S5_rsvqa_lr.json"
BUFFERS_KM = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0)
HR_LINK_KM = (1.0, 5.0, 10.0, 25.0)
R_EARTH = 6378137.0


def merc_to_lat(y):
    return math.degrees(2 * math.atan(math.exp(y / R_EARTH)) - math.pi / 2)


def merc_to_lon(x):
    return math.degrees(x / R_EARTH)


def geokeys(vals):
    n = vals[3]
    return {vals[4 + 4 * i]: vals[4 + 4 * i + 3] for i in range(n)}


def lr_records():
    recs = {}
    for split in ("train", "val", "test"):
        for e in json.loads((LR / f"LR_split_{split}_images.json").read_text())["images"]:
            if e.get("active"):
                assert e["id"] not in recs
                recs[e["id"]] = {**e, "split": split}
    assert len(recs) == 772
    return recs


def footprint(path):
    with tifffile.TiffFile(path) as t:
        p = t.pages[0]
        sx, sy, _ = p.tags[33550].value
        tp = p.tags[33922].value
        gk = geokeys(p.tags[34735].value)
        h, w = p.shape[:2]
    left, top = tp[3] - tp[0] * sx, tp[4] + tp[1] * sy
    return {"left": left, "right": left + w * sx, "top": top, "bottom": top - h * sy,
            "sx": sx, "sy": sy, "epsg": gk.get(3072), "w": w, "h": h}


def rect_gap(a, b):
    dx = max(0.0, max(a[0], b[0]) - min(a[1], b[1]))
    dy = max(0.0, max(a[2], b[2]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


def rect_inter(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[2], b[2]))


def components(n, edges):
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: min(g))


def assign_c(comps, n):
    order = np.random.default_rng(0).permutation(len(comps))
    C, lo, hi = [], math.ceil(0.15 * n), math.floor(0.25 * n)
    for k in order:
        if len(C) >= lo:
            break
        if len(C) + len(comps[k]) <= hi:
            C += comps[k]
    return sorted(C) if lo <= len(C) <= hi else None


def audit_lr():
    recs = lr_records()
    ids = sorted(recs)
    fps, bad_x, bad_y, epsg, scales = {}, 0, 0, Counter(), []
    for i in ids:
        f = footprint(LR / "Images_LR" / f"{i}.tif")
        fps[i] = f
        epsg[f["epsg"]] += 1
        scales.append(f["sx"])
        bad_x += abs(recs[i]["upperleft_map_x"] - f["left"]) > 1e-3
        bad_y += abs(recs[i]["upperleft_map_y"] - f["bottom"]) > 1e-3
    tiles = Counter(re.search(r"_T(\d{2}[A-Z]{3})_", recs[i]["original_name"]).group(1) for i in ids)
    lat = {i: merc_to_lat((fps[i]["top"] + fps[i]["bottom"]) / 2) for i in ids}
    lon = {i: merc_to_lon((fps[i]["left"] + fps[i]["right"]) / 2) for i in ids}
    R = [(fps[i]["left"], fps[i]["right"], fps[i]["bottom"], fps[i]["top"]) for i in ids]
    n = len(ids)
    gap = np.zeros((n, n))
    inter = np.zeros((n, n))
    for a in range(n):
        for b in range(a + 1, n):
            k = math.cos(math.radians((lat[ids[a]] + lat[ids[b]]) / 2))
            gap[a, b] = gap[b, a] = rect_gap(R[a], R[b]) * k / 1000.0
            inter[a, b] = inter[b, a] = rect_inter(R[a], R[b])
    sp = [recs[i]["split"] for i in ids]
    overlap = Counter()
    for a in range(n):
        for b in range(a + 1, n):
            if inter[a, b] > 0 and sp[a] != sp[b]:
                overlap["-".join(sorted((sp[a], sp[b])))] += 1
    qa = json.loads((LR / "all_questions.json").read_text())["questions"]
    qtypes = {i: Counter() for i in ids}
    for q in qa:
        if q.get("active") and q["img_id"] in qtypes:
            qtypes[q["img_id"]][q["type"]] += 1
    scan, frozen = [], None
    for r in BUFFERS_KM:
        edges = [(a, b) for a in range(n) for b in range(a + 1, n) if gap[a, b] <= r]
        comps = components(n, edges)
        sizes = sorted((len(c) for c in comps), reverse=True)
        C = assign_c(comps, n)
        row = {"buffer_km": r, "n_components": len(comps), "largest": sizes[0],
               "largest_frac": sizes[0] / n, "n_comp_ge5": sum(s >= 5 for s in sizes),
               "top5_sizes": sizes[:5], "C_size": len(C) if C else None}
        if C:
            Cset = set(C)
            row["min_gap_C_E_km"] = float(min(gap[a, b] for a in C for b in range(n) if b not in Cset))
            tc = sum((qtypes[ids[a]] for a in C), Counter())
            te = sum((qtypes[ids[b]] for b in range(n) if b not in Cset), Counter())
            row["qtype_share_C"] = {k: v / sum(tc.values()) for k, v in sorted(tc.items())}
            row["qtype_share_E"] = {k: v / sum(te.values()) for k, v in sorted(te.items())}
            row["tiles_C"] = len({re.search(r"_T(\d{2}[A-Z]{3})_", recs[ids[a]]["original_name"]).group(1) for a in C})
        scan.append(row)
        if C and row["largest_frac"] <= 0.5:
            frozen = {"buffer_km": r, "C": [ids[a] for a in C],
                      "E": [ids[b] for b in range(n) if b not in set(C)], "rule": "S5 docstring FREEZE RULE"}
    if frozen is None:
        frozen = {"buffer_km": None, "C": sorted(i for i in ids if recs[i]["split"] == "val"),
                  "E": sorted(i for i in ids if recs[i]["split"] != "val"), "rule": "fallback (S4 yaml)"}
    return {"n_images": n, "epsg_counts": dict(epsg), "json_x_eq_left_violations": int(bad_x),
            "json_y_eq_bottom_violations": int(bad_y),
            "pixel_scale_projected_m": [float(min(scales)), float(max(scales))],
            "ground_pixel_m": [float(min(fps[i]["sx"] * math.cos(math.radians(lat[i])) for i in ids)),
                               float(max(fps[i]["sx"] * math.cos(math.radians(lat[i])) for i in ids))],
            "tiles": dict(tiles), "n_tiles": len(tiles),
            "lat_range": [min(lat.values()), max(lat.values())], "lon_range": [min(lon.values()), max(lon.values())],
            "original_split_overlap_pairs": dict(overlap), "buffer_scan": scan}, frozen


def audit_hr():
    pts = []
    for split in ("train", "val", "test", "test_phili"):
        for e in json.loads((HR / f"USGS_split_{split}_images.json").read_text())["images"]:
            if e.get("active"):
                pts.append((e["upperleft_map_x"], e["upperleft_map_y"], split))
    xy = np.array([(p[0], p[1]) for p in pts])
    k = np.cos(np.radians([merc_to_lat(y) for y in xy[:, 1]]))
    g = xy * k[:, None] / 1000.0           # approx. ground km (local scale)
    out = {"n_active": len(pts), "coordinate_crs": "assumed EPSG:3857 (images not downloaded; unverified)", "link": []}
    for thr in HR_LINK_KM:
        cell = np.floor(g / thr).astype(np.int64)
        buckets = {}
        for i, c in enumerate(map(tuple, cell)):
            buckets.setdefault(c, []).append(i)
        edges = []
        for (cx, cy), members in buckets.items():
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    other = buckets.get((cx + dx, cy + dy))
                    if not other:
                        continue
                    A, B = np.array(members), np.array(other)
                    d = np.linalg.norm(g[A][:, None, :] - g[B][None, :, :], axis=2)
                    ai, bi = np.nonzero(d <= thr)
                    edges += [(A[a], B[b]) for a, b in zip(ai, bi) if A[a] < B[b]]
        comps = components(len(pts), edges)
        sizes = sorted((len(c) for c in comps), reverse=True)
        big = [c for c in comps if len(c) >= 100]
        out["link"].append({"threshold_km": thr, "n_clusters": len(comps), "n_clusters_ge100": len(big),
                            "top_sizes": sizes[:8],
                            "split_mix_of_ge100": [dict(Counter(pts[i][2] for i in c)) for c in sorted(big, key=len, reverse=True)[:8]]})
    return out


def audit_lhrs():
    d = DS / "LHRS-Bench" / "imgs_png"
    kinds = Counter()
    for f in sorted(d.iterdir()):
        head = f.read_bytes()[:8]
        kinds["png" if head.startswith(b"\x89PNG") else "jpeg" if head.startswith(b"\xff\xd8") else "other"] += 1
    return dict(kinds)


def main():
    lr, frozen = audit_lr()
    rep = {"rsvqa_lr": lr, "rsvqa_hr_metadata": audit_hr(), "lhrs_png_dir_magic": audit_lhrs(),
           "rsvqa_lr_frozen_split": {"buffer_km": frozen["buffer_km"], "n_C": len(frozen["C"]),
                                     "n_E": len(frozen["E"]), "rule": frozen["rule"]}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=2))
    SPLIT_OUT.write_text(json.dumps(frozen))
    print(json.dumps({k: v for k, v in lr.items() if k != "buffer_scan"}, indent=1))
    for row in lr["buffer_scan"]:
        print({k: row[k] for k in ("buffer_km", "n_components", "largest", "largest_frac", "n_comp_ge5", "C_size")},
              "minGapCE", row.get("min_gap_C_E_km"), "tilesC", row.get("tiles_C"))
    print("HR:", json.dumps(rep["rsvqa_hr_metadata"], indent=1)[:3000])
    print("LHRS:", rep["lhrs_png_dir_magic"])
    print("FROZEN:", rep["rsvqa_lr_frozen_split"], "sha256", hashlib.sha256(SPLIT_OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
