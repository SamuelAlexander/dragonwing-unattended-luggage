#!/usr/bin/env python3
"""images/hero.gif from the 56 s cut (scripts/render_video.py renders it): its first 32 s,
the hero story with its corner mark, at twice the speed, 10 frames a second, 960 x 720,
96 colours, with a light temporal denoise (hqdn3d, temporal only) so the footage noise
does not cost bytes.

A palette built from the whole clip lets the few pixels in the state colours lose out to
the footage: the amber of a running timer came out beige. So the palette is ffmpeg's
palettegen for the clip, a few colours short, plus the brand's state colours, azure and the
copper accent (RESERVED) put in by hand. paletteuse maps every pixel to the nearest entry,
and amber, red, green and azure keep their meaning.

    python3 scripts/hero_gif.py                 # media/unattended-luggage-56s.mp4 -> images/hero.gif
    python3 scripts/hero_gif.py --check         # also count the state-coloured pixels per frame

Needs ffmpeg (FFMPEG from the environment, as under offload), numpy and Pillow. 4 threads.
HERO_COLOURS and HERO_DN override the palette size and the hqdn3d settings.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
SRC = os.path.join(ROOT, "media", "unattended-luggage-56s.mp4")
OUT = os.path.join(ROOT, "images", "hero.gif")
LIMIT = 10_000_000                   # common upload limits (Hackster, X) start at 10 MB

# brand v4 tokens (~/Projects/studio/brand/tokens.py): the states, the footage default, the accent
RESERVED = {
    "warn": (0xFA, 0xCA, 0x34),
    "alert": (0xF0, 0x34, 0x3A),
    "alert fill": (0xB2, 0x18, 0x20),
    "ok": (0x4E, 0xD6, 0x8C),
    "azure": (0x1E, 0x9E, 0xFF),
    "copper": (0xEC, 0x8A, 0x46),
}
COLOURS = int(os.environ.get("HERO_COLOURS", 96))    # palette size, reserved colours included: 96 keeps it under 10 MB
CHAIN = "setpts=PTS/2,fps=10,scale=960:720:flags=lanczos,hqdn3d=" + os.environ.get("HERO_DN", "0:0:6:6")


def ff(*args):
    subprocess.run([FFMPEG, "-v", "error", "-y", "-threads", "4", *args], check=True)


def build(src, out):
    with tempfile.TemporaryDirectory() as tmp:
        raw = os.path.join(tmp, "raw.png")
        pal = os.path.join(tmp, "pal.png")
        n = COLOURS - len(RESERVED)
        ff("-t", "32", "-i", src, "-vf", f"{CHAIN},palettegen=max_colors={n}:reserve_transparent=0:stats_mode=full", raw)
        colours = [tuple(c) for c in np.asarray(Image.open(raw).convert("RGB")).reshape(-1, 3)[:n]]
        colours += list(RESERVED.values())
        Image.fromarray(np.array(colours + [colours[0]] * (256 - len(colours)), np.uint8).reshape(16, 16, 3)).save(pal)
        ff("-t", "32", "-i", src, "-i", pal, "-lavfi",
           f"[0:v]{CHAIN}[x];[x][1:v]paletteuse=dither=none:diff_mode=rectangle",
           "-loop", "0", out)
    size = os.path.getsize(out)
    print(f"{os.path.relpath(out, ROOT)}: {size:,} bytes")
    return size


def check(path):
    """Pixels within 12 of each reserved colour, per frame: the frame with the most of each."""
    gif = Image.open(path)
    best = {k: (0, 0) for k in RESERVED}
    for i in range(gif.n_frames):
        gif.seek(i)
        a = np.asarray(gif.convert("RGB")).astype(int)
        for k, c in RESERVED.items():
            m = int((np.abs(a - np.array(c)).max(axis=2) <= 12).sum())
            if m > best[k][0]:
                best[k] = (m, i)
    for k, (m, i) in best.items():
        print(f"  {k:10s} {m:7,d} px at most (frame {i}, {i / 10:.1f} s)")
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    size = build(a.src, a.out)
    if a.check and min(m for m, _ in check(a.out).values()) == 0:
        sys.exit("a reserved colour has no pixels left")
    if size >= LIMIT:
        sys.exit(f"{a.out} is {size:,} bytes, over {LIMIT:,}")
