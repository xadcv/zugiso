"""Canton driver: reference render + crops per chunk, resumable, nearest to Zug first.
    uv run --no-project python -I g3dt/canton.py WORKER NWORKERS
Skips chunks without solids and chunks whose ground the probe classes entirely as not 3D. After the crops are cut
the chunk's reference npz is deleted (crops, stats and meta stay; the npz is rebuilt from the tile cache on demand)."""
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import crops  # noqa: E402
import faces as F  # noqa: E402
import gcommon as G  # noqa: E402
import ref  # noqa: E402

LOG = G.GW / "canton.jsonl"


def chunks():
    names = {p.stem for p in (G.PIPE.parent / "public/tiles/0").glob("*.webp")}
    cs = sorted({(int(a) // 4, int(b) // 4) for a, b in (n.split("_") for n in names)})
    return sorted(cs, key=lambda c: (c[0] - 16) ** 2 + (c[1] - 13) ** 2)


def probe_ok(EN):
    p = json.loads((G.GW / "probe.json").read_text())
    a0, b0 = EN.min(0)
    a1, b1 = EN.max(0)
    cls = [v["cls"] for k, v in p.items()
           if a0 - 500 <= int(k.split("_")[0]) * 500 <= a1 and b0 - 500 <= int(k.split("_")[1]) * 500 <= b1]
    return (not cls) or any(c == "3d" for c in cls), len(cls)


def done():
    if not LOG.exists():
        return set()
    recs = [json.loads(line) for line in LOG.read_text().splitlines() if line.strip()]
    last = {tuple(r["chunk"]): r["status"] for r in recs}   # later lines win, so a retried chunk counts once
    return {k for k, v in last.items() if v != "error"}


def main():
    w, nw = int(sys.argv[1]), int(sys.argv[2])
    F.build()
    fin = done()
    for i, (cx, cy) in enumerate(chunks()):
        if i % nw != w or (cx, cy) in fin:
            continue
        t0 = time.time()
        rec = dict(chunk=[cx, cy])
        try:
            try:
                EN, _ = ref.chunk_region(cx, cy)
            except ValueError:
                rec["status"] = "no_solids"
                raise StopIteration
            ok, ncell = probe_ok(EN)
            if not ok:
                rec.update(status="not_3d", cells=ncell)
                raise StopIteration
            npz = ref.build(cx, cy)
            meta = json.loads(str(np.load(npz)["meta"]))
            st = crops.measure(cx, cy, force=True)
            from collections import Counter
            rec.update(status="ok", reg=meta.get("reg"), verdicts=dict(Counter(r["verdict"] for r in st)))
            (G.GW / "ref" / f"{cx}_{cy}.meta.json").write_text(json.dumps(meta))
            Path(npz).unlink()
        except StopIteration:
            pass
        except Exception as e:  # keep going; the log carries the error
            rec.update(status="error", error=repr(e)[:300], tb=traceback.format_exc()[-600:])
        rec["seconds"] = round(time.time() - t0, 1)
        with LOG.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({k: rec[k] for k in ("chunk", "status", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
