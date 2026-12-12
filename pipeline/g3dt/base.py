"""Rebuild the swisstopo / BFS base products this pass needs, if they are missing (the container is ephemeral):
stac_index.json, WORK/buildings/*.npz, RAW/gwr/*.csv, WORK/bldg.npz. Uses the pipeline's own scripts.

    uv run --no-project python -I g3dt/base.py
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]  # python -I

import gcommon as G  # noqa: E402
from gcommon import RAW, WORK  # noqa: E402

GWR_URL = "https://public.madd.bfs.admin.ch/zg.zip"
GWR_FILES = ["gebaeude_batiment_edificio.csv", "eingang_entree_entrata.csv"]


def main():
    G.install_ua()
    if not (WORK.parent / "stac_index.json").exists():
        import stac_index
        stac_index.main()
    if not all((RAW / "gwr" / f).exists() for f in GWR_FILES):
        G.unzip_to(G.get(GWR_URL), RAW / "gwr", GWR_FILES)
        print("gwr", [f.name for f in (RAW / "gwr").iterdir()], flush=True)
    if not (WORK / "bldg.npz").exists():
        import fetch_buildings
        fetch_buildings.main()
        import buildings
        buildings.main()


if __name__ == "__main__":
    main()
