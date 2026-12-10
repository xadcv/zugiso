"""Render one chunk to .work/g3dt/render/<tag>/<cx>_<cy>.npy (palette indices) and a PNG.
Usage: rchunk.py TAG cx cy [cx cy ...]   (set ZUG_G3DT=1 in the env for the g3dt facades)"""
import os, sys, time
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np
from PIL import Image
import render as R

def main():
    tag = sys.argv[1]; xs = list(map(int, sys.argv[2:]))
    out = R.WORK / "g3dt" / "render" / tag; out.mkdir(parents=True, exist_ok=True)
    w = R.World()
    for cx, cy in zip(xs[::2], xs[1::2]):
        t0 = time.time()
        img = w.render_chunk(R.XO + cx * R.CW, R.YO + cy * R.CW)
        np.save(out / f"{cx}_{cy}.npy", img)
        Image.fromarray(R.PAL[np.where(img < 0, R.PAPER, img)]).save(out / f"{cx}_{cy}.png")
        print(tag, cx, cy, f"{time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
