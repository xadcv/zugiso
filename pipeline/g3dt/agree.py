"""Per-field agreement of candidate models with the opus labels on a calibration run.
    uv run --no-project python -I g3dt/agree.py RUN [models...]
Two sets: "clear" = buildings opus calls clear; "gated" = buildings the candidate itself gates in (readable clear
with conf >= READ_CONF, the mapping gate). Per field: raw agreement with a 95 % Wilson interval, the majority
baseline (share of the commonest opus value), Cohen's kappa, and the agreement on the buildings where opus does not
give the majority value (minority-class agreement). storeys: exact and within 1, plus the mean signed error.
bays: within 15 % with no floor of 1. Fields missing from a record are skipped."""
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import gcommon as G  # noqa: E402
from vision import EXTRACT_ENUM  # noqa: E402

READ_CONF = 0.7


def load(run, m):
    return {v["bkey"]: v for v in json.loads((G.GW / "vision" / run / f"res_{m}.json").read_text())}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def enum_stats(pairs):
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    n = len(pairs)
    if n == 0:
        return {"n": 0}
    k = sum(a == b for a, b in pairs)
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    maj, nmaj = ca.most_common(1)[0]
    pe = sum(ca[v] * cb.get(v, 0) for v in ca) / (n * n)
    po = k / n
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    mino = [(a, b) for a, b in pairs if a != maj]
    km = sum(a == b for a, b in mino)
    return {"n": n, "agree": round(po, 3), "ci": wilson(k, n), "base": round(nmaj / n, 3), "kappa": round(kappa, 3),
            "minority": round(km / len(mino), 3) if mino else None, "n_minority": len(mino)}


def score(ref, c, keys):
    row = {}
    for f in EXTRACT_ENUM:
        if f == "readable":
            continue
        row[f] = enum_stats([(ref[k].get(f), c[k].get(f)) for k in keys])
    st = [(ref[k]["storeys"], c[k]["storeys"]) for k in keys]
    n = len(st)
    if n:
        ke = sum(a == b for a, b in st)
        k1 = sum(abs(a - b) <= 1 for a, b in st)
        row["storeys"] = {"n": n, "agree": round(ke / n, 3), "ci": wilson(ke, n), "pm1": round(k1 / n, 3),
                          "bias": round(sum(b - a for a, b in st) / n, 3)}
        bk = sum(abs(ref[k]["bays"] - c[k]["bays"]) <= 0.15 * ref[k]["bays"] for k in keys)
        row["bays_15pct"] = {"n": n, "agree": round(bk / n, 3), "ci": wilson(bk, n)}
    return row


def table(run, models):
    ref = load(run, "opus")
    out = {}
    for m in models:
        c = load(run, m)
        keys = [k for k in ref if k in c]
        clear = [k for k in keys if ref[k]["readable"] == "clear"]
        gated = [k for k in keys if c[k]["readable"] == "clear" and c[k]["conf"].get("readable", 0) >= READ_CONF]
        out[m] = {"n": len(keys),
                  "readable": enum_stats([(ref[k]["readable"], c[k]["readable"]) for k in keys]),
                  "readable_bin": enum_stats([(ref[k]["readable"] == "clear", c[k]["readable"] == "clear") for k in keys]),
                  "gated_opus_clear": f"{sum(ref[k]['readable'] == 'clear' for k in gated)}/{len(gated)}",
                  "clear": score(ref, c, clear), "gated": score(ref, c, gated)}
    return out


if __name__ == "__main__":
    run = sys.argv[1]
    t = table(run, sys.argv[2:] or ["sonnet"])
    (G.GW / "vision" / run / "agreement.json").write_text(json.dumps(t, indent=1))
    for m, r in t.items():
        print(f"== {m}  n={r['n']}  gated opus-clear {r['gated_opus_clear']}")
        for f in ("readable", "readable_bin"):
            s = r[f]
            print(f"{f:13s} agree {s['agree']:.2f} {s['ci']}  base {s['base']:.2f}  kappa {s['kappa']:.2f}")
        for st in ("clear", "gated"):
            print(f"-- set {st}")
            for f, s in r[st].items():
                if not s.get("n"):
                    continue
                ex = (f"base {s['base']:.2f} kappa {s['kappa']:.2f} minority {s['minority']} (n {s['n_minority']})"
                      if "kappa" in s else " ".join(f"{x} {s[x]}" for x in ("pm1", "bias") if x in s))
                print(f"{f:13s} n {s['n']:3d} agree {s['agree']:.2f} {s['ci']}  {ex}")
