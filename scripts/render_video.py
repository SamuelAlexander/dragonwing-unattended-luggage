#!/usr/bin/env python3
"""Render the guide's 56-second video: the hero clip, then the numbers and the link.

   0-32 s    the hero clip (render_hero.py), unchanged
  32-43 s    "Measured on the board": NPU vs CPU per frame, one stream, six streams
  43-50 s    "Tested on public footage": what the ABODA evaluation found
  50-56 s    the title, the repository and the licence

Every number on screen comes from the README's Results section (results/bench/README.md,
results/aboda/eval.md). Silent, with a silent audio track so every platform accepts it.

    python3 render_video.py --hero ../results/wall/hero_4x3.mp4 --out ../media/unattended-luggage-56s.mp4
    python3 render_video.py --hero ../results/wall/hero_4x5.mp4 --out ../media/unattended-luggage-56s-4x5.mp4
    python3 render_video.py --hero ../results/wall/hero_4x5.mp4 --vertical --out ../media/unattended-luggage-short.mp4
    python3 render_video.py --hero ../results/wall/hero_4x3.mp4 --preview 34 41 46 53 --out still.png

Needs numpy, Pillow and ffmpeg (with libx264).
"""

from __future__ import annotations

import argparse
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = os.path.join(HERE, "..", "assets", "fonts")
FPS = 30

# Colours, RGB (the palette of hud.py and render_hero.py)
BG = (10, 11, 13)
CARD = (30, 34, 43)
LINE = (48, 52, 60)
ARROW = (104, 111, 124)
TEXT = (242, 243, 245)
TEXT_2 = (150, 156, 166)
ACCENT = (50, 83, 220)
ACCENT_LINE = (110, 140, 255)

REPO = "github.com/SamuelAlexander/dragonwing-unattended-luggage"

# Scenes after the hero: (name, length in s)
SCENES = [("numbers", 11.0), ("tested", 7.0), ("outro", 6.0)]
XFADE = 0.5                          # from the hero's last frame into the first scene
FADE = 0.35                          # each element fades in over this long


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def mix(c1, c2, f):
    return tuple(int(round(a + (b - a) * f)) for a, b in zip(c1, c2))


class Scenes:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.portrait = H > W
        # 1 unit = 1 px on the 1440x1080 frame; portrait layouts are drawn for 1080 wide
        self.u = W / 1080 if self.portrait else min(W / 1440, H / 1080)
        self.cache = {}

    def px(self, v):
        return int(round(v * self.u))

    def font(self, weight, size):
        key = (weight, self.px(size))
        if key not in self.cache:
            self.cache[key] = ImageFont.truetype(os.path.join(FONTS, f"Montserrat-{weight}.ttf"), key[1])
        return self.cache[key]

    def text(self, d, xy, s, weight, size, col, a, anchor="ls"):
        d.text(xy, s, font=self.font(weight, size), fill=mix(BG, col, a), anchor=anchor)

    def card(self, d, x1, y1, x2, y2, a):
        d.rectangle([x1, y1, x2, y2], fill=mix(BG, CARD, a))
        d.rectangle([x1, y1, x1 + max(3, self.px(6)) - 1, y2], fill=mix(BG, ACCENT, a))

    def title(self, d, s, a, y=None):
        y = self.px(96) if y is None else y
        self.text(d, (self.W / 2, y), s, "ExtraBold", 60, TEXT, a, anchor="ms")

    # ------------------------------------------------------------------ scenes
    def numbers(self, d, t):
        self.title(d, "Measured on the board", ease(t / FADE))
        m = self.px(120) if not self.portrait else self.px(70)
        x1, x2 = m, self.W - m
        top = self.px(170) if not self.portrait else self.px(200)
        gap = self.px(36)
        h1, h2 = self.px(350), self.px(200)
        if self.portrait:
            h1, h2 = self.px(380), self.px(230)
        # 1. one frame through YOLOX: NPU vs CPU, bars to scale
        a = ease((t - 0.4) / FADE)
        y = top
        self.card(d, x1, y, x2, y + h1, a)
        pad = self.px(44)
        self.text(d, (x1 + pad, y + self.px(66)), "YOLOX, one frame, inference only", "Bold", 34, TEXT, a)
        grow = ease((t - 0.9) / 1.4)
        label_w = self.px(300) if not self.portrait else self.px(330)
        bx1, bx2 = x1 + pad + label_w, x2 - pad - self.px(220)
        rows = [("NPU", 4.9, ACCENT, ACCENT_LINE), ("CPU, 8 threads", 35.0, ARROW, TEXT_2)]
        for j, (name, ms, fill, tcol) in enumerate(rows):
            cy = y + self.px(150) + j * self.px(100 if not self.portrait else 130)
            bh = self.px(44)
            self.text(d, (x1 + pad, cy + bh / 2), name, "SemiBold", 32, TEXT_2, a, anchor="lm")
            w = (bx2 - bx1) * ms / 35.0 * grow
            if w >= 1:
                d.rectangle([bx1, cy, bx1 + w, cy + bh], fill=mix(BG, fill, a))
            if grow > 0.05:
                self.text(d, (bx1 + w + self.px(20), cy + bh / 2), f"{ms:.1f} ms", "Bold", 36,
                          tcol, a * ease((grow - 0.05) / 0.3), anchor="lm")
        # 2. and 3. the pipeline: one stream, six streams
        for k, (big, small, t0) in enumerate([("172 FPS", "One 1080p video, end to end, overlay included", 3.2),
                                              ("36.8 FPS each", "Six 1080p videos at once, from files", 5.6)]):
            a = ease((t - t0) / FADE)
            yy = top + h1 + gap + k * (h2 + gap)
            self.card(d, x1, yy, x2, yy + h2, a)
            if self.portrait:
                self.text(d, (x1 + pad, yy + self.px(110)), big, "ExtraBold", 72, TEXT, a)
                self.text(d, (x1 + pad, yy + self.px(176)), small, "SemiBold", 30, TEXT_2, a)
            else:
                self.text(d, (x1 + pad, yy + self.px(104)), big, "ExtraBold", 72, TEXT, a)
                self.text(d, (x1 + pad, yy + self.px(160)), small, "SemiBold", 32, TEXT_2, a)

    def tested(self, d, t):
        self.title(d, "Tested on public footage", ease(t / FADE))
        m = self.px(120) if not self.portrait else self.px(70)
        x1, x2 = m, self.W - m
        top = self.px(190) if not self.portrait else self.px(230)
        h = self.px(230) if not self.portrait else self.px(300)
        gap, pad = self.px(36), self.px(44)
        rows = [("4 of 9", "left bags caught in the ABODA clips", "the corridor and three classrooms", 0.4, TEXT),
                ("0", "false alerts in 11 clips", "a crowded station included", 1.8, TEXT)]
        for k, (big, line1, line2, t0, col) in enumerate(rows):
            a = ease((t - t0) / FADE)
            y = top + k * (h + gap)
            self.card(d, x1, y, x2, y + h, a)
            if self.portrait:
                self.text(d, (x1 + pad, y + self.px(130)), big, "ExtraBold", 96, col, a)
                self.text(d, (x1 + pad, y + self.px(200)), line1, "Bold", 34, TEXT, a)
                self.text(d, (x1 + pad, y + self.px(250)), line2, "SemiBold", 30, TEXT_2, a)
            else:
                self.text(d, (x1 + pad, y + h / 2), big, "ExtraBold", 110, col, a, anchor="lm")
                self.text(d, (x1 + pad + self.px(330), y + h / 2 - self.px(10)), line1, "Bold", 38, TEXT, a)
                self.text(d, (x1 + pad + self.px(330), y + h / 2 + self.px(46)), line2, "SemiBold", 32, TEXT_2, a)
        a = ease((t - 3.4) / FADE)
        y = top + 2 * (h + gap) + self.px(40)
        note = ["Most misses were bags the detector never saw:", "small, on the floor, far from the camera."]
        for j, s in enumerate(note):
            self.text(d, (self.W / 2, y + j * self.px(50)), s, "SemiBold", 32, TEXT_2, a, anchor="ms")

    def outro(self, d, t):
        cy = self.H / 2
        a = ease(t / FADE)
        self.text(d, (self.W / 2, cy - self.px(150)), "No bag left behind", "ExtraBold", 84, TEXT, a, anchor="ms")
        sub = ["Qualcomm IMSDK on the Dragonwing IQ-9075"]
        for j, s in enumerate(sub):
            self.text(d, (self.W / 2, cy - self.px(80) + j * self.px(48)), s, "SemiBold", 38, TEXT_2, a, anchor="ms")
        a = ease((t - 0.6) / FADE)
        f = self.font("Bold", 34)
        lines = [REPO] if not self.portrait else [REPO[:REPO.index("/", 11) + 1], REPO[REPO.index("/", 11) + 1:]]
        tw = max(f.getlength(s) for s in lines)
        pad, lh = self.px(40), self.px(52)
        x1, x2 = self.W / 2 - tw / 2 - pad, self.W / 2 + tw / 2 + pad
        y1, y2 = cy + self.px(10), cy + self.px(120) + (len(lines) - 1) * lh
        self.card(d, x1, y1, x2, y2, a)
        for j, s in enumerate(lines):
            yy = (y1 + y2) / 2 + (j - (len(lines) - 1) / 2) * lh
            d.text((self.W / 2 + self.px(3), yy), s, font=f, fill=mix(BG, TEXT, a), anchor="mm")
        a = ease((t - 1.2) / FADE)
        self.text(d, (self.W / 2, y2 + self.px(80)), "Free guide and code, Apache-2.0", "SemiBold", 34, TEXT_2, a,
                  anchor="ms")

    def frame(self, k):
        """Frame k of the scenes after the hero (RGB array)."""
        t = k / FPS
        img = Image.new("RGB", (self.W, self.H), BG)
        d = ImageDraw.Draw(img)
        for name, length in SCENES:
            if t < length:
                getattr(self, name)(d, t)
                out = np.asarray(img)
                fade = min(1.0, (length - t) / 0.3) if name != SCENES[-1][0] else min(1.0, (length - t) / 0.8)
                if fade < 1.0:
                    out = (BG + (out - np.array(BG)) * max(0.0, fade)).astype(np.uint8)
                return out
            t -= length
        return np.asarray(img)


def hero_frames(path, W, H):
    """Decode the hero clip to RGB frames at its own size."""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdout=subprocess.PIPE)
    n = W * H * 3
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    p.wait()


def size_of(path):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height", "-of", "csv=p=0", path], text=True)
    w, h = out.strip().split(",")
    return int(w), int(h)


def vertical(frame, W, H, VW=1080, VH=1920):
    """Place a 4:5 frame in a 9:16 one: a title above, the board name below."""
    img = Image.new("RGB", (VW, VH), BG)
    img.paste(Image.fromarray(frame).resize((VW, round(H * VW / W)), Image.LANCZOS), (0, (VH - round(H * VW / W)) // 2))
    d = ImageDraw.Draw(img)
    top = (VH - round(H * VW / W)) // 2
    f1 = ImageFont.truetype(os.path.join(FONTS, "Montserrat-ExtraBold.ttf"), 64)
    f2 = ImageFont.truetype(os.path.join(FONTS, "Montserrat-SemiBold.ttf"), 34)
    d.text((VW / 2, top / 2 - 10), "Unattended bag alerts", font=f1, fill=TEXT, anchor="mm")
    d.text((VW / 2, top / 2 + 56), "on one edge board", font=f2, fill=TEXT_2, anchor="mm")
    return np.asarray(img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hero", required=True, help="the hero clip from render_hero.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vertical", action="store_true", help="9:16 for Shorts, Reels and TikTok (give the 4:5 hero)")
    ap.add_argument("--preview", type=float, nargs="*", help="write PNG stills at these times (s) instead")
    a = ap.parse_args()
    W, H = size_of(a.hero)
    sc = Scenes(W, H)
    n_after = int(sum(length for _, length in SCENES) * FPS)
    finish = (lambda f: vertical(f, W, H)) if a.vertical else (lambda f: f)
    OW, OH = (1080, 1920) if a.vertical else (W, H)

    if a.preview is not None:
        hero_len = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                                  "-of", "csv=p=0", a.hero], text=True))
        stem = os.path.splitext(a.out)[0]
        for T in a.preview:
            if T < hero_len:
                raw = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", str(T), "-i", a.hero, "-frames:v", "1",
                                               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
                f = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
            else:
                f = sc.frame(int(round((T - hero_len) * FPS)))
            path = f"{stem}_{T:04.1f}s.png"
            Image.fromarray(finish(f)).save(path)
            print(path)
        return

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OW}x{OH}", "-r", str(FPS),
         "-i", "-", "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
         "-map", "0:v", "-map", "1:a", "-shortest", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-c:a", "aac", "-b:a", "128k", a.out],
        stdin=subprocess.PIPE)
    last = None
    count = 0
    for f in hero_frames(a.hero, W, H):
        enc.stdin.write(finish(f).tobytes())
        last, count = f, count + 1
    nx = int(XFADE * FPS)
    for k in range(n_after):
        f = sc.frame(k)
        if k < nx and last is not None:
            e = ease(k / nx)
            f = (last.astype(np.float32) * (1 - e) + f.astype(np.float32) * e).astype(np.uint8)
        enc.stdin.write(finish(f).tobytes())
    enc.stdin.close()
    enc.wait()
    print(a.out, f"{count} hero frames + {n_after} frames, {(count + n_after) / FPS:.1f} s")


if __name__ == "__main__":
    main()
