#!/usr/bin/env python3
"""Stills for posts after launch, drawn from the datasets and the board runs' track logs.

    uv run --with opencv-python-headless --with pillow --with numpy python scripts/render_cases.py

Writes four 1600x900 PNGs to media/after-launch/ and prints every number they show:
  cases_aboda.png    the 9 timed ABODA clips, one frame each, caught or missed, and how often
                     YOLOX saw a bag between set-down and 20 s after the owner left
  flat_backpack.png  ABODA video 1: the bag's confidence over time, in hand and lying flat
  id_swap.png        ABODA video 11: one tracker ID as a person, then as a suitcase
  caviar_lobby.png   CAVIAR LeftBag: the people found, the ground-truth bag not found
Boxes are the board's detections from results/*_tracks.jsonl; nothing is added. Brand v4
(the studio brand, found through STUDIO): the `low` ground, boxes and labels drawn with
fine.Overlay (azure for the bags YOLOX found, bone corner ticks for people), the chart's
points in copper, the corner mark bone on the ground (tokens.paste_mark). Needs fonttools too.
"""
import csv
import json
import os
import re

import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

STUDIO = os.environ.get("STUDIO", os.path.expanduser("~/Projects/studio"))
sys.path.insert(0, os.path.join(STUDIO, "brand"))
import fine as F  # noqa: E402
import tokens as TK  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "media", "after-launch")
ABODA = os.path.expanduser("~/Datasets/ABODA-master")
CAVIAR = os.path.expanduser("~/Datasets/CAVIAR-leftbag")
BAGS = {"handbag", "backpack", "suitcase"}
W, H = 1600, 900

# Brand v4 tokens (~/Projects/studio/brand/tokens.py)
LINE, HAZE = TK.LINE, TK.HAZE
TEXT, TEXT_2 = TK.TEXT, TK.TEXT_2
COPPER = TK.ACCENT                   # the chart's series
ALERT = TK.ALERT                     # an alert the app raised: as text, Bold 24 px and up
SEED = 7                             # the project's ground seed (media/brand.json)
FONTS = os.path.join(ROOT, "assets", "fonts")


def font(weight, size):
    return ImageFont.truetype(os.path.join(FONTS, f"Montserrat-{weight}.ttf"), size)


def secs(mmss):
    m, s = mmss.split(":")
    return int(m) * 60 + float(s)


def tracks(path):
    out = []
    for line in open(path):
        r = json.loads(line)
        out.append(((r["pts"] if r["pts"] is not None else r["ts"]) / 1e9, r["boxes"]))
    return out


def at(log, t):
    return min(log, key=lambda e: abs(e[0] - t))


def frame_at(path, t=None, index=None):
    cap = cv2.VideoCapture(path)
    if index is None:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
    else:
        for _ in range(index + 1):
            ok, f = cap.read()
    cap.release()
    assert ok, (path, t, index)
    return Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))


def wrap(d, text, f, width):
    lines, cur = [], ""
    for word in text.split():
        nxt = (cur + " " + word).strip()
        if d.textlength(nxt, font=f) > width and cur:
            lines.append(cur)
            cur = word
        else:
            cur = nxt
    return lines + [cur]


def canvas(title, subtitle, h=H):
    """Title and a subtitle wrapped to the width; returns the image, its drawer and the y below."""
    im = TK.ground((W, h), "low", seed=SEED)
    d = ImageDraw.Draw(im)
    d.text((60, 44), title, font=font("ExtraBold", 46), fill=TEXT)
    f = font("SemiBold", 24)
    lines = wrap(d, subtitle, f, W - 120)
    for i, line in enumerate(lines):
        d.text((60, 108 + i * 34), line, font=f, fill=TEXT_2)
    return im, d, 108 + len(lines) * 34 + 30


def paste_tile(im, frame, box, boxes=(), highlight=None, extra=()):
    """frame scaled into box=(x, y, w, h), in a 1 px hairline; boxes are the log's normalised
    [tid, label, conf, x, y, w, h], drawn with the brand's overlay: a bag YOLOX found in azure
    with its label and confidence on an ink plate, people as bone corner ticks (a highlighted
    track: its box and label). extra: (xywh in tile px, colour, label) drawn as boxes too."""
    x0, y0, bw, bh = box
    tile = frame.resize((bw, bh), Image.LANCZOS)
    o = F.Overlay(tile, s=max(0.55, bw / 1000))
    for tid, lab, conf, x, y, w, h in boxes:
        r = (x * bw, y * bh, w * bw, h * bh)
        if highlight is not None and tid != highlight:
            continue
        if lab in BAGS or highlight is not None:
            col = F.AZURE if lab in BAGS else F.PINK
            o.box(r, col)
            o.chip(r[0], r[1], f"{lab} {conf:.0f}%", box=r)
        elif lab == "person":
            o.ticks(r)
    for r, col, text in extra:
        o.box(r, col)
        o.chip(r[0], r[1], text, box=r)
    im.paste(o.render(), (x0, y0))
    ImageDraw.Draw(im).rectangle((x0 - 1, y0 - 1, x0 + bw, y0 + bh), outline=LINE, width=1)


def save(im, name):
    """The corner mark, bone on the ground, bottom right on the 60 px margin; write the still."""
    TK.paste_mark(im, im.width - 60, im.height - 28, "r")
    im.save(os.path.join(OUT, name), optimize=True)
    print(f"{name}: mark bottom right")


def cases():
    alerts = {}
    for row in json.load(open(os.path.join(ROOT, "results", "aboda", "eval.json"))).get("takes", []):
        if row.get("alert_t") is not None:
            alerts[row["take"]] = row["alert_t"]
    if not alerts:  # eval.json keeps the per-take table in eval.md
        for line in open(os.path.join(ROOT, "results", "aboda", "eval.md")):
            m = re.match(r"\| (aboda_v\d+) \| True \| True \| ([\d.]+) \|", line)
            if m:
                alerts[m.group(1)] = float(m.group(2))
    rows = list(csv.DictReader(open(os.path.join(ROOT, "test-data", "aboda", "labels.csv"))))
    im, d, top = canvas(f"{len(rows)} bags left behind, {len(alerts)} alerts",
                        "ABODA, one frame per clip. Most misses are bags the detector rarely or never saw. "
                        "Blue: bags YOLOX found on the board. White corners: people.", h=1460)
    tw, gx = 470, 50
    for i, r in enumerate(rows):
        take = r["take"]
        log = tracks(os.path.join(ROOT, "results", "aboda", f"{take}_tracks.jsonl"))
        sd, ol = secs(r["set_down"]), secs(r["owner_leaves"])
        win = [b for t, b in log if sd <= t < ol + 20]
        seen = 100 * sum(any(x[1] in BAGS for x in b) for b in win) / len(win)
        t = alerts.get(take, ol + 11)
        n = int(take.split("_v")[1])
        fr = frame_at(os.path.join(ABODA, f"video{n}.avi"), t)
        th = 313
        fw = min(tw, round(th * fr.width / fr.height))  # 3:2 clips fill the slot; 4:3 ones are centred
        x, y = 60 + (i % 3) * (tw + gx), top + (i // 3) * (313 + 100)
        paste_tile(im, fr, (x + (tw - fw) // 2, y, fw, th), at(log, t)[1])
        if take in alerts:
            label, colour = f"Video {n}: alert at {t:.1f} s", ALERT
        else:
            label, colour = f"Video {n}: no alert", TEXT_2
        d.text((x, y + 313 + 10), label, font=font("Bold", 24), fill=colour)
        d.text((x, y + 313 + 44), f"a bag detected in {seen:.0f}% of frames", font=font("SemiBold", 18), fill=TEXT_2)
        print(f"cases: {take} t={t:.2f} alert={take in alerts} bag_seen={seen:.1f}% of {len(win)} frames")
    save(im, "cases_aboda.png")


def flat_backpack():
    log = tracks(os.path.join(ROOT, "results", "aboda", "aboda_v1_tracks.jsonl"))
    pts = []
    for t, boxes in log:
        for tid, lab, conf, x, y, w, h in boxes:
            cx = x + w / 2
            if lab in BAGS and 0.19 <= cx <= 0.33 and 38 <= t <= 75:
                pts.append((t, conf))
    carried = [(c, t) for t, c in pts if 40 <= t < 42]
    flat = [(c, t) for t, c in pts if t >= 55]
    im, d, top = canvas(f"In hand: up to {max(carried)[0]:.0f}%. Lying flat: {max(flat)[0]:.0f}% at most.",
                        "ABODA video 1: the backpack's confidence from YOLOX on the board, frame by frame. "
                        "So the app confirms a new bag at 25%, then keeps it down to 12%.")
    # chart
    cx0, cy0, cw, ch = 60, top, 940, 810 - top
    d.line((cx0, cy0 + ch - 50, cx0 + cw, cy0 + ch - 50), fill=LINE, width=2)       # the baseline; no panel
    t0, t1, vmax = 38, 75, 70
    X = lambda t: cx0 + 50 + (t - t0) / (t1 - t0) * (cw - 80)
    Y = lambda v: cy0 + ch - 50 - v / vmax * (ch - 90)
    for v in (0, 25, 50):
        d.text((cx0 + 8, Y(v) - 10), f"{v}%", font=font("SemiBold", 16), fill=TEXT_2)
    for v, name in ((25, "new bag: 25%"), (12, "keep: 12%")):
        d.line((X(t0), Y(v), X(t1), Y(v)), fill=HAZE, width=2)
        d.text((X(t1) - 130, Y(v) - 24), name, font=font("SemiBold", 16), fill=TEXT_2)
    for t, c in pts:
        d.ellipse((X(t) - 2.5, Y(c) - 2.5, X(t) + 2.5, Y(c) + 2.5), fill=COPPER)
    for t in range(40, 76, 5):
        d.text((X(t) - 14, cy0 + ch - 36), f"{t} s", font=font("SemiBold", 16), fill=TEXT_2)
    # phases from results/aboda/track_stats.md: held until 42 s, upright on the floor, flat from 55 s
    for t in (42, 55):
        d.line((X(t), cy0 + 12, X(t), cy0 + ch - 50), fill=LINE, width=2)
    for t, name in ((38.6, "in hand"), (42.6, "upright on the floor"), (55.6, "lying flat")):
        d.text((X(t), cy0 + 16), name, font=font("Bold", 18), fill=TEXT)
    # two frames
    src = os.path.join(ABODA, "video1.avi")
    tc, tf = max(carried)[1], max(flat)[1]
    for k, (t, cap) in enumerate(((tc, f"{tc:.1f} s, in hand"), (tf, f"{tf:.1f} s, lying flat"))):
        x, y = 1060, top + k * 340
        boxes = [b for b in at(log, t)[1] if b[1] in BAGS or b[1] == "person"]
        paste_tile(im, frame_at(src, t), (x, y, 400, 300), boxes)
        d.text((x, y + 304), cap, font=font("Bold", 18), fill=TEXT)
    print(f"flat_backpack: {len(carried)} in hand, max {max(carried)[0]:.1f}% at {tc:.2f} s; "
          f"{len(flat)} flat, max {max(flat)[0]:.1f}% at {tf:.2f} s")
    save(im, "flat_backpack.png")


def id_swap(tid=2):
    log = tracks(os.path.join(ROOT, "results", "aboda", "aboda_v11_tracks.jsonl"))
    as_person = max(((t, b) for t, bs in log for b in bs if b[0] == tid and b[1] == "person"), key=lambda e: e[1][2])
    as_bag = max(((t, b) for t, bs in log for b in bs if b[0] == tid and b[1] in BAGS), key=lambda e: e[1][2])
    im, d, top = canvas("Same track ID, two different things",
                        f"ABODA video 11, a crowded station: the tracker's ID {tid}, at its most confident as each. "
                        "So the app ties a bag to where it rests, not to an ID.")
    src = os.path.join(ABODA, "video11.avi")
    for k, (t, b) in enumerate((as_person, as_bag)):
        x = 60 + k * 760
        paste_tile(im, frame_at(src, t), (x, top, 720, 480), [b], highlight=tid)
        d.text((x, top + 496), f"ID {tid} at {t:.1f} s: {b[1]}, {b[2]:.0f}%", font=font("Bold", 26), fill=TEXT)
        print(f"id_swap: ID {tid} at {t:.2f} s as {b[1]} {b[2]}%")
    swaps, ids = re.search(r"^video 11: (\d+) of (\d+) track IDs", open(os.path.join(ROOT, "results", "aboda", "track_stats.md")).read(), re.M).groups()
    d.text((60, top + 560), f"In this clip, {swaps} of the tracker's {ids} IDs were a person at one moment and a bag at another.",
           font=font("SemiBold", 20), fill=TEXT_2)
    save(im, "id_swap.png")


def caviar_lobby(frame_no=1150):
    xml = open(os.path.join(CAVIAR, "LeftBag.xml")).read()
    body = re.search(rf'<frame number="{frame_no}">(.*?)</frame>', xml, re.S).group(1)
    gt = [dict(re.findall(r'(\w+)="(\d+)"', b)) for b in re.findall(r"<box (.*?)/>", body)]
    log = tracks(os.path.join(ROOT, "results", "caviar", "caviar_leftbag_tracks.jsonl"))
    t = frame_no / 25
    boxes = at(log, t)[1]
    window = [b for tt, b in log if 945 / 25 <= tt <= 1354 / 25]
    bag_frames = sum(any(x[1] in BAGS for x in b) for b in window)
    im, d, top = canvas("From above, the people but not the bag",
                        "CAVIAR LeftBag. White corners: people YOLOX found on the board. Pink: the bag, from "
                        "CAVIAR's own hand-made labels.")
    x0, y0, bw, bh = 60, top, 880, 660
    sx, sy = bw / 384, bh / 288
    gt_boxes = []
    for g in gt:
        xc, yc, w, h = (int(g[k]) for k in ("xc", "yc", "w", "h"))
        gt_boxes.append((((xc - w / 2) * sx, (yc - h / 2) * sy, w * sx, h * sy), F.PINK, "bag, CAVIAR's label"))
    paste_tile(im, frame_at(os.path.join(CAVIAR, "LeftBag.mpg"), index=frame_no), (x0, y0, bw, bh), boxes,
               extra=gt_boxes)
    tx = 1000
    lines = [("The bag stood there for", TEXT_2), (f"{(1354 - 945) / 25:.0f} seconds.", TEXT),
             ("YOLOX reported a bag in", TEXT_2), (f"{bag_frames} of {len(window)} frames.", TEXT),
             ("COCO's bags are mostly", TEXT_2), ("carried, seen from the side.", TEXT_2),
             ("From overhead, a detector", TEXT_2), ("needs training on exactly that.", TEXT_2)]
    for i, (s, c) in enumerate(lines):
        d.text((tx, 200 + i * 48 + (i // 2) * 30), s, font=font("Bold" if c == TEXT else "SemiBold", 30), fill=c)
    print(f"caviar_lobby: frame {frame_no}, gt boxes {gt}, bag in {bag_frames} of {len(window)} frames while it stood")
    save(im, "caviar_lobby.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cases()
    flat_backpack()
    id_swap()
    caviar_lobby()
