"""Rebuild the inputs render.py needs (the container is ephemeral). Each step runs only if its output is missing.

    uv run --no-project python -I g3dt/world.py
"""
import os
import subprocess
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]  # python -I

import gcommon as G  # noqa: E402
from common import RAW, WORK  # noqa: E402

AV_URL = "https://geodienste.ch/downloads/interlis/av/ZG/av_ZG_lv95.zip"
STEPS = [  # (script and args, output that marks it done); "py:" runs a Python expression
    (["base"], WORK / "bldg.npz"),
    (["fetch_rasters.py"], WORK / "rasters_done.json"),
    (["parse_av.py"], WORK / "av.pkl"),
    (["fetch_bathy.py"], RAW / "bathy" / "aeg"),
    (["fetch_roads.py"], WORK / "tlm_roads.pkl"),
    (["py:import rails; rails.load_av()"], WORK / "rails_av.pkl"),
    (["trees.py"], WORK / "trees_raw.npy"),
    (["prep.py"], WORK / "surf_ramp.npy"),
    (["golf.py"], RAW / "osm" / "golf.pkl"),
    (["motorway.py", "fetch"], RAW / "osm" / "mw"),
    (["motorway.py", "build"], WORK / "signs.pkl"),
]


def main():
    G.install_ua()
    av = RAW / "av" / "av_ZG_lv95.zip"
    if not av.exists():
        av.parent.mkdir(parents=True, exist_ok=True)
        av.write_bytes(G.get(AV_URL))
    for cmd, done in STEPS:
        if done.exists():
            print("skip", cmd[0], flush=True)
            continue
        print("run", cmd[0], flush=True)
        if cmd[0] == "base":
            import base
            base.main()
            continue
        head = "import sys, runpy; sys.path[:0] = ['g3dt', '.']; import gcommon; gcommon.install_ua(); "
        if cmd[0].startswith("py:"):
            boot = head + cmd[0][3:]
        else:
            boot = head + f"sys.argv = {cmd!r}; runpy.run_path({cmd[0]!r}, run_name='__main__')"
        env = dict(os.environ, GDAL_HTTP_USERAGENT=G.UA)
        r = subprocess.run(["uv", "run", "--no-project", "python", "-I", "-c", boot], cwd=G.PIPE, env=env)
        if r.returncode:
            raise SystemExit(f"{cmd[0]} failed with {r.returncode}")
    # scripts above also write viewer data; the committed copies stay as they are
    subprocess.run(["git", "checkout", "--", "public/data"], cwd=G.PIPE.parent)


if __name__ == "__main__":
    main()
