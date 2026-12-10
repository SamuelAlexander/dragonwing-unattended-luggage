#!/usr/bin/env python3
"""Sam's mark on a published image: the small corner mark, and the 3 % pattern behind the
background (the studio brand skill, 2026-12-10; same values as brand tokens.paste_bug and
paste_pattern).

    python3 scripts/brand_mark.py images/overlay.png               # corner mark, in place
    python3 scripts/brand_mark.py images/how-it-works.png --pattern
    python3 scripts/brand_mark.py images/hero.gif                  # every frame, via ffmpeg

The mark is 3.5 % of the image height (24 px at least) at 35 % white, 3 % of the height in
from the edges, in the quietest corner: bottom-right unless something a reader needs is
there, then bottom-left, top-right, top-left. --corner forces one. --pattern lays the
pattern only over pixels of the brand background colour, so it never sits under text, a
card or footage. Run it once per rendered file: it does not detect an existing mark.

Needs Pillow and numpy; GIFs also need ffmpeg (the arm64 one, /opt/homebrew/bin).

This repo's images, each stamped once on its fresh render (the margins clear table and panel
borders; checked by eye at full size):
    brand_mark.py --corner br --margin 0.05 --margin-x 0.12 images/overlay.png
    brand_mark.py --pattern images/how-it-works.png
    brand_mark.py --pattern --margin 0.07 images/hackster/project-structure.png \
        images/hackster/the-pipeline-element-by-element.png
    brand_mark.py --pattern --corner br --margin 0.1 --margin-x 0.125 images/hackster/results.png
    brand_mark.py --pattern --corner br --margin 0.1 --margin-x 0.16 \
        images/hackster/step-3-run-the-luggage-app-on-a-video.png
    brand_mark.py images/hero.gif                     # top-right, the corner the HUD leaves clear
    brand_mark.py --pattern media/thumbs/hackster-cover-4x3.png media/thumbs/hackster-cover-diagram-4x3.png
images/hackster/the-decision.png carries the mark in its HTML; render_cases.py and
render_video.py stamp their own output.
"""
import argparse
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image

LOGO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "logo")
BACKGROUNDS = [(10, 11, 13), (8, 9, 12)]  # the brand --bg, and render_hero's frame background
ORDER = ("br", "bl", "tr", "tl")
QUIET = 6.0                               # grey-level spread below which a corner counts as empty
FFMPEG = "/opt/homebrew/bin/ffmpeg" if os.path.exists("/opt/homebrew/bin/ffmpeg") else "ffmpeg"


def mark_image(H, alpha=0.35, frac=0.035, minimum=24):
    """The mark as an RGBA image sized for a frame H px high, and the visible mark's w and h."""
    mark_h = max(minimum, frac * H)
    size = round(mark_h / 0.8935)            # the PNG is square, the mark 89.35 % of its side
    mark = Image.open(os.path.join(LOGO, "sam-mark-white-512.png")).convert("RGBA").resize((size, size), Image.LANCZOS)
    mark.putalpha(mark.getchannel("A").point(lambda v: round(v * alpha)))
    return mark, mark_h * 104 / 117.779, mark_h


def placement(W, H, corner, mark, margin=0.03, margin_x=None):
    """Top-left paste position of the mark PNG, and the box the visible mark covers."""
    img, mw, mh = mark
    m = margin * H
    mx = m if margin_x is None else margin_x * H
    cx = W - mx - mw / 2 if corner[1] == "r" else mx + mw / 2
    cy = H - m - mh / 2 if corner[0] == "b" else m + mh / 2
    box = (int(cx - mw / 2), int(cy - mh / 2), int(cx + mw / 2), int(cy + mh / 2))
    return (round(cx - img.width / 2), round(cy - img.height / 2)), box


def busyness(frames, box, pad=12):
    """How much is going on under the mark: the largest grey-level spread over the frames."""
    x1, y1, x2, y2 = box
    out = 0.0
    for f in frames:
        g = np.asarray(f.convert("L").crop((max(0, x1 - pad), max(0, y1 - pad), x2 + pad, y2 + pad)), np.float32)
        out = max(out, float(g.std()))
    return out


def choose(frames, mark, corner=None, margin=0.03, margin_x=None):
    W, H = frames[0].size
    scores = {c: busyness(frames, placement(W, H, c, mark, margin, margin_x)[1]) for c in ORDER}
    if corner:
        return corner, scores
    for c in ORDER:
        if scores[c] < QUIET:
            return c, scores
    best = min(scores.values())   # all busy, often the same panel edge in every corner: keep the
    return next(c for c in ORDER if scores[c] <= best + 1.0), scores   # preferred corner on a tie


def with_pattern(img):
    """The 3 % pattern over the pixels that are exactly the background colour."""
    rgb = img.convert("RGB")
    a = np.asarray(rgb)
    shares = {c: float((a == np.array(c)).all(axis=2).mean()) for c in BACKGROUNDS}
    bg = max(shares, key=shares.get)       # the gutter around a table or panel, or a frame's background
    if shares[bg] < 0.05:
        raise SystemExit("no brand background colour in this image; leave --pattern off")
    W, H = rgb.size
    s = H / 1080
    tile = Image.open(os.path.join(LOGO, "pattern-tile.png")).convert("RGBA")
    tile = tile.resize((max(1, round(240 * s)), max(1, round(416 * s))), Image.LANCZOS)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for ty in range(0, H, tile.height):
        for tx in range(0, W, tile.width):
            layer.alpha_composite(tile, (tx, ty))
    patterned = Image.alpha_composite(rgb.convert("RGBA"), layer).convert("RGB")
    mask = Image.fromarray(((a == np.array(bg)).all(axis=2) * 255).astype(np.uint8))
    rgb.paste(patterned, (0, 0), mask)
    return rgb


def stamp(img, corner=None, frames=None, margin=0.03, margin_x=None):
    """img with the corner mark; frames (default [img]) decide the corner. Returns (img, corner)."""
    mark = mark_image(img.height)
    c, _ = choose(frames or [img], mark, corner, margin, margin_x)
    pos, _ = placement(img.width, img.height, c, mark, margin, margin_x)
    out = img.convert("RGB")
    out.paste(mark[0], pos, mark[0])
    return out, c


def gif_frames(path, every=5):
    im = Image.open(path)
    frames = []
    for i in range(getattr(im, "n_frames", 1)):
        if i % every == 0:
            im.seek(i)
            frames.append(im.convert("RGB"))
    return frames


def stamp_gif(path, corner=None, margin=0.03):
    frames = gif_frames(path)
    W, H = frames[0].size
    mark = mark_image(H)
    c, scores = choose(frames, mark, corner, margin)
    pos, _ = placement(W, H, c, mark, margin)
    with tempfile.TemporaryDirectory() as tmp:
        mp = os.path.join(tmp, "mark.png")
        mark[0].save(mp)
        out = os.path.join(tmp, "out.gif")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-i", path, "-i", mp, "-filter_complex",
                        f"[0:v][1:v]overlay={pos[0]}:{pos[1]},split[a][b];[a]palettegen[p];"
                        "[b][p]paletteuse=dither=none", "-loop", "0", out],
                       check=True)
        os.replace(out, path)
    return c, scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--pattern", action="store_true", help="also lay the 3 %% pattern over the background")
    ap.add_argument("--corner", choices=ORDER, help="put the mark here instead of the quietest corner")
    ap.add_argument("--margin", type=float, default=0.03,
                    help="distance from the edges, a fraction of the height (more to clear a panel border)")
    ap.add_argument("--margin-x", type=float, help="distance from the side edge, if not --margin")
    a = ap.parse_args()
    for f in a.files:
        if f.lower().endswith(".gif"):
            c, scores = stamp_gif(f, a.corner, a.margin)
        else:
            img = Image.open(f)
            if a.pattern:
                img = with_pattern(img)
            mark = mark_image(img.height)
            c, scores = choose([img], mark, a.corner, a.margin, a.margin_x)
            img, c = stamp(img, c, margin=a.margin, margin_x=a.margin_x)
            img.save(f)
        print(f"{f}: mark {c} (corner spread " + ", ".join(f"{k} {v:.1f}" for k, v in scores.items()) + ")")


if __name__ == "__main__":
    main()
