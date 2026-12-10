"""Per-field agreement of candidate models with the opus labels on a calibration run.
    uv run --no-project python -I g3dt/agree.py RUN [models...]
Enums: exact match. storeys: exact and within 1. bays: within 20 % (or 1). readable: exact; the other fields are
scored only on buildings opus calls clear."""
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import gcommon as G  # noqa: E402
from vision import EXTRACT_ENUM  # noqa: E402


def load(run, m):
    return {v["bkey"]: v for v in json.loads((G.GW / "vision" / run / f"res_{m}.json").read_text())}


def table(run, models):
    ref = load(run, "opus")
    out = {}
    for m in models:
        c = load(run, m)
        keys = [k for k in ref if k in c]
        clear = [k for k in keys if ref[k]["readable"] == "clear"]
        row = {"n": len(keys), "n_clear": len(clear)}
        row["readable"] = sum(ref[k]["readable"] == c[k]["readable"] for k in keys) / max(1, len(keys))
        row["readable_bin"] = sum((ref[k]["readable"] == "clear") == (c[k]["readable"] == "clear") for k in keys) / max(1, len(keys))
        for f in EXTRACT_ENUM:
            if f != "readable":
                row[f] = sum(ref[k][f] == c[k][f] for k in clear) / max(1, len(clear))
        row["storeys"] = sum(ref[k]["storeys"] == c[k]["storeys"] for k in clear) / max(1, len(clear))
        row["storeys_pm1"] = sum(abs(ref[k]["storeys"] - c[k]["storeys"]) <= 1 for k in clear) / max(1, len(clear))
        row["bays_20pct"] = sum(abs(ref[k]["bays"] - c[k]["bays"]) <= max(1, 0.2 * ref[k]["bays"]) for k in clear) / max(1, len(clear))
        out[m] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}
    return out


if __name__ == "__main__":
    run = sys.argv[1]
    t = table(run, sys.argv[2:] or ["sonnet", "haiku"])
    (G.GW / "vision" / run / "agreement.json").write_text(json.dumps(t, indent=1))
    fields = [k for k in next(iter(t.values())) if k not in ("n", "n_clear")]
    print("field".ljust(14), *[m.rjust(8) for m in t])
    for f in fields:
        print(f.ljust(14), *[f"{t[m][f]:8.2f}" for m in t])
    print("n/n_clear".ljust(14), *[f"{t[m]['n']}/{t[m]['n_clear']}".rjust(8) for m in t])
