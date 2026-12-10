"""Phase 0: pre-register the validation of the Google 3D Tiles facade pass.

Writes g3dt/validate_spec.json: metrics, thresholds, hold-out samples and calibration areas, all drawn with one
fixed seed before any Google tile is requested. Uses swisstopo and BFS data only. The file is frozen once
committed: a later run refuses to overwrite it and prints the difference instead.

    uv run --no-project python -I g3dt/p0_spec.py            # write (first run) or verify (later runs)
"""
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]  # python -I

import base  # noqa: E402
import faces as F  # noqa: E402
import gcommon as G  # noqa: E402
from common import E0, KH, N0, RAW, S, WORK  # noqa: E402

XO, YO, CW = -43008, -54272, 2048        # render.py canvas origin and chunk size (px)
ZYTTURM = 191781411
POSE = G.PIPE / "pose_inputs"
MUNI = {1701: "Baar", 1702: "Cham", 1703: "Huenenberg", 1704: "Menzingen", 1705: "Neuheim", 1706: "Oberaegeri",
        1707: "Risch", 1708: "Steinhausen", 1709: "Unteraegeri", 1710: "Walchwil", 1711: "Zug"}
HILL = {1704, 1705}
LIDAR_BLOCK_M, LIDAR_FRAC = 2.0, 0.20
RATER_N, RATER_MIN_FACE_M2 = 120, 20.0


# ------------------------------------------------------------------ strata
def gklas_group(k):
    if k == 1110:
        return "res1"            # one dwelling
    if k in (1121, 1122, 1130):
        return "resN"            # two or more dwellings, communal residences
    if 1211 <= k <= 1241 or k in (1261, 1262, 1263, 1264, 1272, 1273, 1275):
        return "service"         # hotel, office, retail, transport, culture, school, hospital, worship
    if k in (1242, 1251, 1252, 1265, 1271, 1274, 1276, 1277, 1278):
        return "work"            # garage, industry, storage, sport hall, farm, other
    return "none"                # no GWR class


def era_group(gbaup):
    if gbaup == 0:
        return "unknown"
    if gbaup <= 8012:
        return "pre1946"
    if gbaup <= 8015:
        return "1946_1980"
    if gbaup <= 8019:
        return "1981_2000"
    return "post2000"


def lidar_holdout(E, N):
    """True for swissSURFACE3D raster cells (cell centre E, N in LV95) that are held out: 20 % of the 2 m blocks,
    chosen by a seeded integer hash. Vectorised; the single definition used by every phase."""
    i = np.floor(np.asarray(E, np.float64) / LIDAR_BLOCK_M).astype(np.uint64)
    j = np.floor(np.asarray(N, np.float64) / LIDAR_BLOCK_M).astype(np.uint64)
    with np.errstate(over="ignore"):
        x = i * np.uint64(0x9E3779B97F4A7C15) ^ (j + np.uint64(G.SEED)) * np.uint64(0xC2B2AE3D27D4EB4F)
        x ^= x >> np.uint64(31)
        x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(29)
        x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(32)
    return (x >> np.uint64(11)).astype(np.float64) / 2.0 ** 53 < LIDAR_FRAC


def building_tier(area_a, area_b, area_c):
    """Tier of a building from its camera-facing face area per tier (Phase 1 and 2)."""
    tot = area_a + area_b + area_c
    if tot <= 0:
        return "C"
    if area_a >= 0.5 * tot:
        return "A"
    return "B" if area_a + area_b >= 0.5 * tot else "C"


def draw_raters(eligible, tier_of):
    """The rater sample: 40 buildings per tier. eligible: rows (bkey, gklas group, era, municipality) as stored in
    WORK/g3dt/rater_frame.json; tier_of: bkey -> 'A' | 'B' | 'C'. Within a tier the frame is sorted by class
    group, era, municipality and seeded hash (implicit stratification) and sampled systematically with a seeded
    start. A tier with fewer than 40 buildings gives all it has; the shortfall goes to the next tier (A, B, C)."""
    out, carry = [], 0
    for tier in "ABC":
        rows = sorted((r for r in eligible if tier_of.get(r[0], "C") == tier),
                      key=lambda r: (r[1], r[2], r[3], G.h01("rater", r[0])))
        want = RATER_N // 3 + carry
        n = min(want, len(rows))
        carry = want - n
        if n:
            step = len(rows) / n
            start = G.h01("rater-start", tier) * step
            out += [dict(bkey=rows[int(start + k * step)][0], tier=tier) for k in range(n)]
    return out


# ------------------------------------------------------------------ data
def load():
    base.main()
    d = np.load(WORK / "bldg.npz")
    info = json.loads(str(d["info"]))
    keys = F.bkeys(info, d["bmin"], d["bmax"])
    gg, gastw = {}, {}
    with open(RAW / "gwr" / "gebaeude_batiment_edificio.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                e = int(r["EGID"])
            except ValueError:
                continue
            gg[e] = int(r["GGDENR"] or 0)
            gastw[e] = int(float(r["GASTW"])) if r["GASTW"] else 0
    ent = []
    with open(RAW / "gwr" / "eingang_entree_entrata.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["DKODE"] and r["DKODN"] and r["EGID"].isdigit():
                ent.append((int(r["EGID"]), int(r["EDID"] or 0)))
    return d, info, keys, gg, gastw, ent


def chunk_of(d, info):
    c = 0.5 * (d["bmin"][:, :2] + d["bmax"][:, :2]).astype(np.float64)
    z = d["bmin"][:, 2].astype(np.float64)
    X = S * (c[:, 0] - c[:, 1])
    Y = -0.5 * S * (c[:, 0] + c[:, 1]) - KH * z
    return np.floor((X - XO) / CW).astype(int), np.floor((Y - YO) / CW).astype(int)


def muni_of(d, gg, info):
    """Municipality number per solid: GWR GGDENR, else the municipality polygon of the plan centre."""
    import shapely
    from pyproj import Transformer
    from shapely.geometry import Polygon
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    polys = {}
    for k, v in json.loads((G.PIPE.parent / "public/data/boundaries.json").read_text())["municipalities"].items():
        rings = v["rings"] if isinstance(v, dict) and "rings" in v else v
        geoms = []
        for poly in (rings if isinstance(rings[0][0][0], list) else [rings]):
            r = [np.array(tr.transform(np.array(x)[:, 0], np.array(x)[:, 1])).T for x in poly]
            geoms.append(Polygon(r[0], r[1:]).buffer(0))
        polys[int(k)] = shapely.unary_union(geoms)
    c = 0.5 * (d["bmin"][:, :2] + d["bmax"][:, :2]) + [E0, N0]
    out = np.array([gg.get(b["egid"], 0) for b in info])
    for k, g in polys.items():
        m = (out == 0) & shapely.contains_xy(g, c[:, 0], c[:, 1])
        out[m] = k
    return out


def calibration_areas(info, cx, cy, muni):
    cells = Counter(zip(cx.tolist(), cy.tolist()))
    stat = {}
    for c in cells:
        m = (cx == c[0]) & (cy == c[1])
        ii = np.nonzero(m)[0]
        up = np.array([info[i]["gbaup"] for i in ii])
        kl = np.array([info[i]["gklas"] for i in ii])
        known = int((up > 0).sum())
        stat[c] = dict(n=len(ii), known=known, sub=int(((up >= 8014) & (up <= 8017)).sum()),
                       old=int(((up == 8011) & (up > 0)).sum()), farm=int((kl == 1271).sum()),
                       hill=float(np.isin(muni[ii], list(HILL)).mean()))
    alt = [(int(cx[i]), int(cy[i])) for i, b in enumerate(info) if b["egid"] == ZYTTURM][0]
    sub = max((c for c in stat if c != alt and stat[c]["n"] >= 150 and stat[c]["sub"] >= 0.5 * max(stat[c]["known"], 1)),
              key=lambda c: (stat[c]["sub"], -c[1], -c[0]))
    rur = max((c for c in stat if c not in (alt, sub) and 100 <= stat[c]["n"] <= 400 and stat[c]["hill"] > 0.5),
              key=lambda c: (stat[c]["n"], -c[1], -c[0]))
    out = {}
    for name, c, rule in (
            ("altstadt", alt, "the render chunk that holds the Zytturm (EGID 191781411)"),
            ("suburb_1960_1990", sub, "of the chunks with >= 150 solids of which >= 50 % of those with a GWR period "
             "are GBAUP 8014-8017 (1961-1990): the one with the most such buildings"),
            ("rural_village", rur, "of the chunks with 100-400 solids, most of them in Menzingen or Neuheim (the two "
             "hill municipalities without a town): the one with the most solids")):
        m = (cx == c[0]) & (cy == c[1])
        mu = Counter(MUNI.get(int(k), "?") for k in muni[m])
        out[name] = dict(chunk=[c[0], c[1]], screen_px=[XO + c[0] * CW, YO + c[1] * CW, CW, CW], rule=rule,
                         solids=int(m.sum()), gbaup_1961_1990=stat[c]["sub"], gbaup_to_1919=stat[c]["old"],
                         farm=stat[c]["farm"], municipalities=dict(mu.most_common()))
    return out, {k: np.nonzero((cx == v["chunk"][0]) & (cy == v["chunk"][1]))[0] for k, v in out.items()}


def landmark_egids():
    """EGIDs with a hand-made facade: sites.LANDMARK, sites.GRID, sites.WALL_RAMP, sites.FASCIA, render.LANDMARK and the
    bespoke-style EGIDs (ARENA_EGID, UPTOWN_EGID, GLASS_TOWERS), read from the source text of
    render.py (importing it would start the renderer)."""
    import re
    import sites
    eg = {int(e) for e in list(sites.LANDMARK) + list(sites.GRID) + list(sites.WALL_RAMP) + list(sites.FASCIA)}
    src = (G.PIPE / "render.py").read_text()
    blk = src[src.index("\nLANDMARK = {"):]
    blk = blk[:blk.index("\n}")]
    eg |= {int(x) for x in re.findall(r"^\s*(\d{5,}):", blk, re.M)}
    for name in ("ARENA_EGID", "UPTOWN_EGID"):                  # bespoke styles outside LANDMARK
        eg |= {int(x) for x in re.findall(rf"^{name} = (\d+)", src, re.M)}
    m = re.search(r"^GLASS_TOWERS = \{([^}]*)\}", src, re.M)
    eg |= {int(x) for x in re.findall(r"\d{5,}", m.group(1))}
    return sorted(eg)


# ------------------------------------------------------------------ spec
def metrics():
    return {
        "coverage_tiers": {
            "unit": "camera-facing face (faces.py); weights are visible face area",
            "visible_area": "face area not hidden from the map camera: 0.5 m samples on the face, rays along the view "
                            "vector against the swissBUILDINGS3D solids and swissALTI3D; computed in Phase 1 with no Google input",
            "texel_density": "area-weighted median over the mesh triangles hit by the face's rays of "
                             "sqrt(3D triangle area / UV triangle area in texels), cm per texel",
            "valid_fraction": "share of the face's 0.25 m ray samples that hit the mesh within +-1.5 m of the wall plane",
            "A": {"max_cm_per_texel": 15, "min_valid": 0.70}, "B": {"max_cm_per_texel": 35, "min_valid": 0.40},
            "C": "the rest, and every face with > 20 % of its hits on a tile that fails registration",
            "stop_if": "tier A + B < 40 % of visible facade area (calibration areas, then canton)"},
        "registration": {
            "unit": "registration tile: the leaf tiles under one ancestor whose box side is nearest 200 m",
            "transform": "rigid, 6 parameters, per tile, after the datum chain ECEF ITRF2014 at the tile epoch -> ETRS89 "
                         "(plate motion) -> LV95 -> LHN95 (CHGeo2004)",
            "icp": "Open3D point-to-plane, Tukey loss k = 0.3 m, mesh vertices against LOD2 roof planes and swissALTI3D "
                   "ground; correspondence distance 1.5 m",
            "gate_fit": {"roof_rms_m_max": 0.30, "inlier_min": 0.80, "inlier_distance_m": 0.5,
                         "translation_m_max": 3.0, "rotation_deg_max": 0.5,
                         "constraint": ">= 3 roof planes, condition number of the normal covariance <= 50; a tile "
                                       "without them takes the median transform of passing tiles within 1 km"},
            "gate_holdout": {"data": "held-out swissSURFACE3D cells on LOD2 roofs, 1 m inside the roof outline",
                             "median_abs_dz_m_max": 0.30, "share_within_0.5m_min": 0.80,
                             "horizontal": "the (dx, dy) in +-1.5 m (0.1 m steps) that minimises the robust dz spread of the "
                                           "held-out cells must lie within 0.35 m (one map pixel) of zero",
                             "note": "a tile must pass gate_fit and gate_holdout; neither reads the other's data"}},
        "identity": {
            "rule": "a face is usable only if its tile passed registration and >= 60 % of its rays (5 cm grid, from 2 m "
                    "in front of the wall plane to 1.5 m behind) hit the mesh within +-1.5 m of the plane, after masking "
                    "rays whose hit is nearer to another solid's wall or roof than to this face, and vegetation",
            "min_hit_fraction": 0.60, "plane_tolerance_m": 1.5,
            "min_face": {"length_m": 3.0, "height_m": 2.5},
            "else": "usable = false, facade fields null, the renderer keeps its prior"},
        "radiometry": {
            "roof_split": "roofs of a tile by parity of a seeded hash of the solid key: fit half, test half",
            "gate": {"heldout_roof_median_dE2000_max": 5.0},
            "fail": "colour fields of the tile's faces are null; geometry fields may stay",
            "lit": "report the share of usable faces with < 20 % lit pixels; their colour confidence is multiplied by 0.5"},
        "lidar_height": {
            "data": "held-out swissSURFACE3D cells (lidar_holdout) on LOD2 roofs, 1 m inside the roof outline",
            "statistic": "per building: median of (registered mesh height - cell height) over its held-out roof cells",
            "population": "buildings with >= 1 usable face and >= 20 held-out roof cells; the count without is reported",
            "pass": {"abs_delta_m_max": 0.5, "share_min": 0.95},
            "also_report": ["the same for LOD2 roof height against the held-out cells (baseline)",
                            "the share excluded for < 20 cells", "results split by tier and calibration area"]},
        "lidar_relief": {
            "features": "projecting features the parse reports on usable faces: balcony stacks and oriels, depth >= 0.6 m "
                        "in front of the LOD2 wall plane, width >= 1.5 m; and recessed ground storeys (arcades)",
            "evidence": "projections: held-out swissSURFACE3D cells 0.25-1.5 m outside the wall line, over the feature's "
                        "u range, stand >= 2 m above swissALTI3D. Arcades: the cadastral survey's Einzelobjekt "
                        "'uebriger_Gebaeudeteil' or a GWR entrance under the wall line. Neither is read by Phases 1-6",
            "pass": {"agreement_min": 0.80},
            "agreement": "balanced: mean of (share of parsed features with evidence) and (share of evidence features, "
                         "on usable faces, that the parse reports)",
            "guard": "n >= 50 parsed features, else the metric is 'not assessable' and does not count as a pass"},
        "gwr_storeys": {
            "data": "GWR GASTW > 0. Phases 1-6 load building records through a function that drops GASTW and the "
                    "entrance table; diagnostics on calibration areas may read them, so the test population excludes "
                    "the calibration areas and the hand-made facades",
            "statistic": "fitted storey count of a face (ground storey plus window rows on the wall) equals GASTW",
            "population": "tier A, usable, not propagated, principal faces (face height >= 0.7 x the building's tallest "
                          "camera-facing face) of buildings in gwr_holdout",
            "pass": {"exact_share_min": 0.90},
            "guards": ["the same statistic for today's renderer (storeys implied by the prior style on the same faces) "
                       "is reported; the fit must exceed it",
                       "confusion matrix fitted x GASTW, and split by roof type (pitched: attic trap) and by GKLAS group",
                       "secondary, not for the pass: exact or GASTW - 1 on pitched roofs; all faces; per building (mode of faces)"]},
        "gwr_entrances": {
            "data": "GWR entrance coordinates (DKODE, DKODN) of buildings in gwr_holdout",
            "population": "entrances within 2 m of a usable, not propagated camera-facing face (the nearest wall line "
                          "of their own building); entrances at the building coordinate (within 0.5 m of GKODE, GKODN) "
                          "are dropped as unlocated",
            "statistic": "the entrance's position along the wall falls, within +-0.75 m, in a ground-storey bay the "
                         "record marks door, shop front, arcade or garage",
            "pass": {"hit_share_min": 0.80},
            "guards": ["chance rate = share of the same faces' ground-storey length so marked, dilated by 0.75 m; "
                       "pass also needs hit share - chance rate >= 0.30",
                       "report by tier and GKLAS group"]},
        "photo_identity": {
            "data": "pose_inputs/target_check.json: 30 hand-checked Mapillary photo / building pairs (15 yes, 12 no, 3 unsure)",
            "rule": "predict yes if, with the photo's SfM pose (computed position, computed compass angle, camera "
                    "parameters, level horizon, camera 2 m above swissALTI3D), >= 30 % of the area of some camera-side "
                    "face of the building projects inside the frame unoccluded by other solids and terrain, and the "
                    "building's visible faces cover >= 2 % of the frame (panoramas: of the 90 deg crop toward the face)",
            "pass": "all 15 yes kept and all 12 no rejected; the 3 unsure are not scored",
            "note": "tests the photo instrument (SfM pose + swisstopo geometry), with no Google input. If it fails, "
                    "photo_lattice is reported as 'instrument failed' and does not count as a pass. The thresholds are "
                    "fixed here and are not tuned on target_check"},
        "photo_lattice": {
            "data": "pose_inputs/views_lens.json: 679 views, 353 photos, 235 buildings. No phase before 7 reads "
                    "pose_inputs or the photos",
            "usable_view": "passes the photo_identity rule; the face is usable and not propagated; perspective or fisheye "
                           "camera; incidence <= 60 deg; the face spans >= 150 px; >= 2 storeys x 2 bays in frame",
            "statistic": "mean distance (px, capped at 12 px, photo scaled to 1600 px width) from samples on the "
                         "projected window outlines of the fitted lattice to the nearest Canny edge (sigma 1.5, "
                         "hysteresis 0.1 / 0.2 of the maximum gradient), minimised over a shift of +-1.5 m along the "
                         "wall and +-1.0 m in height (0.1 m steps) to absorb pose error",
            "null": "199 lattices per view: the lattices fitted to other buildings (seeded draw) whose bay pitch or "
                    "storey pitch differs by >= 15 % from this face's, scored with the same shift search",
            "beats": "the fitted lattice scores lower than at least 180 of the 199 (rank p <= 0.10)",
            "pass": {"share_of_usable_views_min": 0.80},
            "guards": ["n usable views >= 40, else 'not assessable'",
                       "the same test for today's renderer lattice on the same views is reported",
                       "direction of the distance differs from the brief (predicted -> Canny, not Canny -> predicted): "
                       "street clutter makes most Canny pixels irrelevant to the lattice"]},
        "raters": {
            "kit": "static HTML page from our own renders only: per building one pair of crops (render without and with "
                   "facades_g3dt.json), same frame, left / right by seeded coin, no labels, one forced choice plus 'same'",
            "sample": "draw_raters(): 40 buildings per tier, drawn after Phase 2 fixes the tiers, by the rule and frame "
                      "frozen here (rater_frame_sha256)",
            "statistic": "over pairs that differ in >= 1 % of the building's wall pixels: mean over buildings of the "
                         "share of raters who prefer the new render ('same' counts half)",
            "pass": {"prefer_new_min": 0.70, "ci95_lower_min": 0.50},
            "ci": "percentile bootstrap, 10 000 resamples of buildings and of raters, seed 20261210",
            "guards": [">= 5 raters and >= 60 differing pairs, else 'not assessable'",
                       "identical pairs are counted and reported, not shown",
                       "left-side preference share is reported (position bias)"],
            "run_by": "the user; this pass builds the kit only"},
        "coverage_honesty": {
            "report": ["share of visible facade area per tier A, B, C", "share usable", "share with a measured record",
                       "share propagated (same building, cluster neighbour)", "share kept at the prior, with the reason "
                       "(tile failed, identity failed, too small, radiometry failed, low confidence)"],
            "pass": "none: abstention is a result"},
        "parse_fit": {
            "frozen_at_checkpoint_2": "g3dt/fit_config.json: parse thresholds, loss weight, CMA-ES settings, the "
                                      "confidence function and the confidence a record needs to replace the prior. "
                                      "After checkpoint 2 the code changes only for bugs the reviewer found",
            "loss": "mean dE2000 over valid pixels + lambda (1 - SSIM on L*), reference area-downsampled to 0.354 m/px",
            "write_rule": "a record replaces the prior only if the face is usable and the fitted loss is below the loss "
                          "of today's parameters on the same reference by the margin in fit_config.json",
            "face_disagreement": {"bay_pitch_rel": 0.15, "storey_pitch_rel": 0.10, "ramp_dE2000": 10.0,
                                  "propose_per_face_support_if_share_of_buildings_gt": 0.25},
            "palette": {"propose_extension_if_p75_dE2000_gt": 10.0}},
        "vision": {
            "use": "discrete traits the parse leaves undecided, and the calibration set; 4 x 4 contact sheets, index labels only",
            "reference": "labels by the 'opus' subagent on the calibration sheets",
            "first_pass_gate": {"agreement_with_reference_min": 0.85, "cohen_kappa_min": 0.60,
                                "test_retest_min": 0.90, "per": "trait",
                                "test_retest": "every calibration cell appears on two sheets at different positions"},
            "choice": "the cheaper of haiku and sonnet that passes on every trait; else sonnet first pass and opus escalation",
            "escalate": "cells with confidence below the lowest confidence bin whose calibration agreement is >= 0.90",
            "abstain": "still below that confidence after escalation: trait null",
            "max_sheets_without_asking": 500},
    }


def main():
    d, info, keys, gg, gastw, ent = load()
    f = F.build()
    cx, cy = chunk_of(d, info)
    muni = muni_of(d, gg, info)
    areas, area_idx = calibration_areas(info, cx, cy, muni)
    lm = landmark_egids()
    pilot = sorted({str(p["egid"]) for p in json.loads((POSE / "pilot.json").read_text())})
    calib_keys = sorted(({keys[i] for v in area_idx.values() for i in v} | {str(e) for e in lm}) - set(pilot))
    photo_dev = sorted(k for k in pilot if G.h01("photo-split", k) < 0.5)
    photo_final = sorted(k for k in pilot if G.h01("photo-split", k) >= 0.5)
    cam = f["cam"]
    # ---- rater frame
    fa = Counter()
    big = Counter()
    for k, a, c in zip(f["bkey"], f["area"], cam):
        if c:
            fa[str(k)] += float(a)
            big[str(k)] = max(big[str(k)], float(a))
    first = {}
    for i, k in enumerate(keys):
        first.setdefault(k, i)
    frame = sorted([k, gklas_group(info[i]["gklas"]), era_group(info[i]["gbaup"]), MUNI.get(int(muni[i]), "none")]
                   for k, i in first.items() if big[k] >= RATER_MIN_FACE_M2)
    G.GW.mkdir(parents=True, exist_ok=True)
    (G.GW / "rater_frame.json").write_text(json.dumps(frame))
    strata = Counter((r[1], r[2]) for r in frame)
    # ---- GWR hold-out
    cal = set(calib_keys)
    egid_solids = {b["egid"] for b in info if b["egid"]}
    chunk_keys = {keys[i] for v in area_idx.values() for i in v}       # pilot buildings in a chunk stay out too
    hold = sorted(e for e in egid_solids if str(e) not in cal | chunk_keys and gastw.get(e, 0) > 0)
    ent_hold = sorted(x for x in ent if x[0] in egid_solids and str(x[0]) not in cal | chunk_keys)
    (G.GW / "gwr_holdout.json").write_text(json.dumps(dict(gastw_egids=hold, entrances=ent_hold)))
    # ---- photo hold-out
    views = json.loads((POSE / "views_lens.json").read_text())
    tc = json.loads((POSE / "target_check.json").read_text())
    photo_ids = sorted({v["id"] for vs in views.values() for v in vs} | {p["id"] for ps in tc.values() for p in ps})
    in_cal = sum(1 for k in views if k in cal)
    vdev = sum(len(v) for k, v in views.items() if k in set(photo_dev))
    vfin = sum(len(v) for k, v in views.items() if k in set(photo_final))
    tdev = sum(1 for k in tc if k in set(photo_dev))
    # ---- lidar hold-out self-test
    rng = np.random.default_rng(G.SEED)
    t = lidar_holdout(2670000 + rng.random(400000) * 30000, 1210000 + rng.random(400000) * 30000)
    faces_tbl = dict(
        definition="faces.py: wall triangles of one building key grouped by outward direction (5 deg) and wall line "
                   "(1 m), as render.wall_tops; camera-facing = outward normal azimuth 135-315 deg",
        solids=len(info), solids_with_egid=int(sum(1 for b in info if b["egid"])), building_keys=len(first),
        faces=int(len(cam)), faces_camera_facing=int(cam.sum()),
        faces_orientation_undecided=int(f["ambiguous"].sum()),
        area_m2_all=round(float(f["area"].sum())), area_m2_camera_facing=round(float(f["area"][cam].sum())),
        area_m2_orientation_undecided=round(float(f["area"][f["ambiguous"]].sum())),
        camera_facing_fit_size=int((cam & (f["length"] >= 3.0) & (f["height"] >= 2.5)).sum()),
        faces_sha256=G.sha([[str(a), str(b)] for a, b in zip(f["bkey"][cam], f["face_id"][cam])]))
    spec = dict(
        title="Zug facades from Google Photorealistic 3D Tiles: pre-registered validation",
        frozen="This file is written once, before any Google tile is requested. Changes go in 'amendments' with "
               "date, reason and the user's OK; thresholds and samples above are never edited in place.",
        seed=G.SEED,
        camera=dict(projection="x = 2(a - b), y = -(a + b) - 2.449 h; a, b = LV95 - (2 670 000, 1 210 000)",
                    metres_per_px=0.354, view="to NE, elevation 30 deg", sun=dict(azimuth=250, elevation=38)),
        base_data=dict(buildings="swissBUILDINGS3D 3.0", register="GWR, canton ZG (public.madd.bfs.admin.ch)",
                       terrain="swissALTI3D", surface="swissSURFACE3D raster, 0.5 m (the pipeline's product; "
                       "the classified point cloud is not used)", ortho="SWISSIMAGE 10 cm", survey="AV (cadastral survey)"),
        faces=faces_tbl,
        calibration_areas=areas,
        calibration_set=dict(
            rule="every solid whose plan centre projects into one of the three chunks, plus the hand-made facades "
                 "(sites.LANDMARK, GRID, WALL_RAMP, FASCIA; render.LANDMARK), minus the 283 pilot buildings of "
                 "pose_inputs/pilot.json, which are reserved for the photo test: their tiles are processed with the "
                 "Altstadt chunk, but no threshold is tuned on them and no diagnostic reads their GWR values",
            pilot_reserved=len(pilot), pilot_sha256=G.sha(pilot),
            hand_made_egids=len(lm), building_keys=len(calib_keys), keys_sha256=G.sha(calib_keys),
            use="tunes parse and fit thresholds; never counted as proof"),
        holdouts=dict(
            lidar=dict(rule=f"swissSURFACE3D raster cells whose centre lies in a held-out {LIDAR_BLOCK_M:g} m block; "
                            f"{LIDAR_FRAC:.0%} of blocks by seeded hash (p0_spec.lidar_holdout)",
                       enforcement="Phases 1-6 read the raster through one loader that sets held-out cells to NaN "
                                   "(vegetation masks fill them from the nearest kept cell); only Phase 2's hold-out "
                                   "gate and Phase 7 read them",
                       checkpoint_2="held-out cells inside the three chunks are read at checkpoint 2; lidar metrics "
                                    "are therefore reported for the canton and for the canton without the chunks",
                       share_in_self_test=round(float(t.mean()), 4)),
            gwr=dict(rule="GASTW and entrance coordinates of every building outside the calibration set",
                     checkpoint_2="the calibration-area run reports the GWR metrics on calibration buildings as "
                                  "indicative only; the pass is decided on this hold-out at checkpoint 3",
                     gastw_buildings=len(hold), entrances=len(ent_hold),
                     sha256=G.sha(dict(gastw_egids=hold, entrances=ent_hold)), list="WORK/g3dt/gwr_holdout.json",
                     enforcement="Phases 1-6 load building records without GASTW and never open the entrance table"),
            photos=dict(rule="every photo of pose_inputs/views_lens.json and target_check.json; no photo is a fit input",
                        photos=len(photo_ids), views=int(sum(len(v) for v in views.values())), buildings=len(views),
                        buildings_in_calibration_set=in_cal,
                        split=dict(rule="pilot buildings by seeded hash h01('photo-split', key) < 0.5",
                                   dev=dict(buildings=len(photo_dev), views=vdev, target_check_buildings=tdev,
                                            opened="checkpoint 2"),
                                   final=dict(buildings=len(photo_final), views=vfin,
                                              target_check_buildings=len(tc) - tdev, opened="checkpoint 3 only"),
                                   note="photo_lattice passes on the final half alone; photo_identity is scored once, "
                                        "on all 30 pairs, at checkpoint 2 (it has no Google input and no tunable part)"),
                        target_check=dict(Counter(p["target"] for ps in tc.values() for p in ps)),
                        files_sha256={n: G.file_sha(POSE / n) for n in
                                      ("views_lens.json", "target_check.json", "faces.json", "pilot.json", "mly_index2.json")},
                        enforcement="only p7_validate.py opens pose_inputs/ and RAW/photos"),
            raters=dict(rule="draw_raters() in p0_spec.py: 40 per tier (A, B, C), implicit stratification by GKLAS "
                             "group, GBAUP era, municipality, seeded hash; systematic draw",
                        n=RATER_N, frame="buildings with a camera-facing face of >= 20 m2",
                        frame_size=len(frame), frame_sha256=G.sha(frame), list="WORK/g3dt/rater_frame.json",
                        building_tier="A if >= 50 % of camera-facing area is tier A; else B if >= 50 % is A or B; else C",
                        frame_by_class_and_era={f"{a}|{b}": n for (a, b), n in sorted(strata.items())},
                        frame_by_municipality=dict(sorted(Counter(r[3] for r in frame).items())))),
        metrics=metrics(),
        output=dict(file="pipeline/facades_g3dt.json", key="(egid or b-key, face_id)", source="google_3dtiles",
                    rollback="delete the file and re-render: the map returns to today's"),
        amendments=[])
    txt = json.dumps(spec, indent=1, ensure_ascii=False) + "\n"
    if G.SPEC.exists():
        old = G.SPEC.read_text()
        if old == txt:
            print("validate_spec.json verified: unchanged")
        else:
            a = json.loads(old)
            b = json.loads(txt)
            a.pop("amendments", None), b.pop("amendments", None)
            print("validate_spec.json is frozen and differs from a fresh draw in:",
                  [k for k in b if a.get(k) != b[k]] or "amendments only")
        return
    G.SPEC.write_text(txt)
    print("wrote", G.SPEC, len(txt), "bytes")
    print(json.dumps(dict(faces=faces_tbl, areas=areas, calib=len(calib_keys), gwr=len(hold), ent=len(ent_hold),
                          photos_in_cal=in_cal, frame=len(frame)), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
