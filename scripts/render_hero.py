#!/usr/bin/env python3
"""Render the guide's hero clip: a 32 s story told with very little text.

   0-10.8 s   one camera, full size: a man takes off his backpack, the app pairs the bag
              with its owner; he walks off and the alert timer starts counting.
  10.8-12 s   the view zooms out into a wall of six cameras with a dashboard.
  12-20.3 s   two other cameras reach the alert, then the corridor. Each alert takes a
              snapshot of the bag that flies to the "Security desk" panel: what the app
              publishes over MQTT and Redis, shown as the desk would see it.
  20.3-22.6 s the corridor's alert comes to the front, full size.
  22.6-32 s   how it works: the cameras shrink into a box, the alert card into the
              security desk, and the board appears between them with the IMSDK pipeline
              in two lanes: the video on one side, beside Qualcomm's product photo of the
              IQ-9075 EVK, and the AI path on the other. Each element is shown by name,
              what it does in plain words, and the hardware it runs on; our Python is the
              card with its name in copper. A frame then runs through it, twice. (The
              README's diagram, images/how-it-works.png, is the still version of this frame:
              images/src/how-it-works.html.)

An illustration, made offline like render_wall.py: every tile plays an ABODA clip with
the board's recorded tracker output replayed through the real logic (luggage.py) from
the start of the clip. Curation only removes distracting detections (bags outside the
staged scenes, people cut off by the frame edge) and holds a left bag's box steady;
nothing is added.

Brand v4: needs fonttools and the studio brand (STUDIO, default ~/Projects/studio); FFMPEG
from the environment encodes (x264, CRF 14, 4 threads).

    python3 render_hero.py --size 1440x1080 --out hero_4x3.mp4
    python3 render_hero.py --size 1080x1350 --out hero_4x5.mp4     # portrait, 4:5
    python3 render_hero.py --size 1080x1350 --preview 3 6 9 10 13 19 22   # PNG stills
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hud as H  # noqa: E402
from render_wall import Tile, bgr  # noqa: E402

# Brand v4 (studio brand/, found through STUDIO): petrol panels, bone type, copper on what the
# frame is about, and on footage the brand's overlay (fine.draw_luggage). Red, amber and green
# mean the app's states only: alert raised to the desk, owner away (timer running), all clear.
STUDIO = os.environ.get("STUDIO", os.path.expanduser("~/Projects/studio"))
sys.path.insert(0, os.path.join(STUDIO, "brand"))
import fine as FN  # noqa: E402
import tokens as TK  # noqa: E402
from PIL import Image  # noqa: E402

BG = TK.INK                          # the frame behind the wall (a hero has no ground)
PANEL = TK.PETROL                    # dashboard panels, the diagram's boxes
TEXT, TEXT_2, LINE = TK.TEXT, TK.TEXT_2, TK.LINE
ALERT, ALERT_FILL, WARN, OK = TK.ALERT, TK.ALERT_FILL, TK.WARN, TK.OK
COPPER = TK.ACCENT                   # the title's key word and the reader's code, nothing else
EVENT_STYLE = {                      # event -> (text, colour): states in their colour, the rest calm
    "bag_set_down": ("Bag set down", TEXT_2),
    "owner_away": ("Owner away", WARN),
    "alert": ("Unattended bag", ALERT),
    "cleared": ("Owner back", OK),
    "owner_back": ("Owner back", OK),
}

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
FPS = 30
DURATION = 32.0
CLOCK0 = 8 * 3600 + 41 * 60 + 52     # wall clock at T = 0

# Story timing (s)
ZOOM = (10.8, 12.0)                  # the corridor shrinks into its tile
FADE_IN = (11.2, 12.3)               # the other tiles and the dashboard appear
OUT = (20.3, 20.9)                   # the newest alert card comes to the front
END = 22.6                           # the finale: how it works
SHOW = 0.35                          # alert: the red label shows first, then...
FLASH = 0.12                         # ...a snapshot flash on the camera...
FLY = 0.8                            # ...and its flight to the desk (flash included)
WIPE = 0.3                           # the desk card unrolls from the snapshot

CAPTIONS = [                         # (start, end, text)
    (0.0, 3.8, "Someone sets a backpack down"),
    (4.2, 7.6, "The bag is paired with its owner"),
    (7.8, 11.2, "The owner leaves. A timer starts."),
    (11.4, 13.3, "Every camera runs the same check"),
    (13.4, 17.4, "After 10 seconds, the bag is flagged"),
    (17.6, 22.5, "Alerts go to the security desk"),
]

# Finale, in seconds after END: the wall and the alert card fly into a diagram of the
# IMSDK pipeline running on the board
F_MORPH = 0.9                        # tiles -> the cameras box, alert card -> the desk
F_TITLE = (0.5, 1.05)
F_BOARD = (0.45, 1.05)               # the board's box, photo and name
F_CARD, F_CARD_DT = 0.8, 0.1         # the pipeline's cards appear one after another
F_RAIL = (1.0, 1.8)                  # the video's own path
F_LINKS = (1.75, 2.25)               # arrows in and out
CHASES = (2.45, 5.6)                 # a frame runs through the pipeline (start times)
STEP = 0.3                           # one hop of a run
TITLE = "No bag left behind"
TITLE_KEY = "behind"                 # in copper
# The pipeline as drawn: element, what it does, where it runs (None: no chip), and when a
# run lights it (hops after the run starts). Two lanes: the video on the left (decoder,
# composer, encoder), the AI path on the right. The decoder feeds both (a tee); our
# Python's overlay joins the video at the composer, its alerts leave through IMSDK's
# publishers.
CARDS = {
    "dec": ("v4l2h264dec", "Decode the video", "CODEC", 1),
    "conv": ("qtimlvconverter", "Resize frames for the model", "GPU", 2),
    "tfl": ("qtimltflite", "YOLOX finds people and bags", "NPU", 3),
    "post": ("qtimlpostprocess", "Turn its output into boxes", "CPU", 4),
    "trk": ("qtiobjtracker", "Give each one an ID", "CPU", 5),
    "py": ("luggage.py", "Your code: owner + timer", "CPU", 6),
    "mix": ("qtivcomposer", "Add the overlay", "GPU", 7),
    "msg": ("qtimsgpub · qtiredissink", "Send alerts over MQTT and Redis", None, 7),
    "enc": ("v4l2h264enc", "Compress the video", "CODEC", 8),
}
ORDER = list(CARDS)                  # the order they appear in
SLOT = {"dec": (0, 0), "mix": (0, 4), "enc": (0, 5),                        # (lane, row)
        "conv": (1, 0), "tfl": (1, 1), "post": (1, 2), "trk": (1, 3), "py": (1, 4), "msg": (1, 5)}
LINKS = [("dec", "conv"), ("conv", "tfl"), ("tfl", "post"), ("post", "trk"), ("trk", "py"),
         ("py", "mix"), ("py", "msg"), ("mix", "enc")]
# The rest of a run, in hops: the frame also goes straight down the video lane, then the
# alert reaches the desk and the video the screen.
H_RAIL = (1.6, 6.9)
H_DESK = (7.2, 8.2)
H_SCREEN = (8.3, 9.3)
CARD_FILL = TK.PETROL_LIT            # an IMSDK element
GLOW_FILL = TK.TEAL                  # ...while a frame passes
OURS_FILL = TK.PETROL_LIT            # our Python: its name in copper, a copper rule as long as the name
OURS_GLOW = TK.TEAL
CHIP_FILL = TK.LINE                  # where it runs
ARROW = TK.HAZE                      # connectors
BOARD_PHOTO = os.path.join(ROOT, "assets", "iq9075_evk_quiet.png")   # Qualcomm product photo, its violet taken down (brand v4)

# Hero windows: clip time = start + T. The corridor (STAR) leads the story; Room B
# alerts at T = 13.5, Room A at 15.9, the corridor at 18.3. Room A is a closer crop of
# the same classroom as Room B, so the wall does not show one view twice.
TILES = [
    dict(cam="CAM 01", name="Room B", clip=10, start=43.7, bags=(0.05, 0.25, 0.45, 0.60)),
    dict(cam="CAM 02", name="Sidewalk", clip=2, start=20.0, bags=None),
    dict(cam="CAM 03", name="Room A", clip=9, start=33.9, bags=(0.45, 0.15, 0.75, 0.50),
         crop=(240, 0, 480, 360)),
    dict(cam="CAM 04", name="Concourse", clip=11, start=48.0, bags=None, crop=(0, 24, 608, 456)),
    dict(cam="CAM 05", name="Corridor", clip=1, start=40.0, bags=(0.10, 0.55, 0.40, 0.85),
         crop=(16, 60, 480, 360)),
    dict(cam="CAM 06", name="Lobby", clip=5, start=0.0, bags=None),
]
STAR = 4                             # the corridor


def ease(x):                         # smooth step, 0..1
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def lerp(a, b, f):
    return a + (b - a) * f


def mix(c1, c2, f):                  # RGB blend
    return tuple(int(lerp(a, b, f)) for a, b in zip(c1, c2))


def clock(T):
    s = int(CLOCK0 + T) % 86400
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


def visible(b):
    """Share of a crop-normalized box that lies inside the frame."""
    x1, y1 = max(0.0, b.x), max(0.0, b.y)
    x2, y2 = min(1.0, b.x + b.w), min(1.0, b.y + b.h)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return (x2 - x1) * (y2 - y1) / max(1e-6, b.w * b.h)


class Hero:
    def __init__(self, W, Hh, aboda, logs):
        self.W, self.H = W, Hh
        self.portrait = Hh > W
        self.u = (W if self.portrait else Hh) / 1080
        self.tiles = [Tile(c, aboda, logs) for c in TILES]
        self.bold = H._Text(os.path.join(H.FONT_DIR, "Montserrat-Bold.ttf"))
        self.semi = H._Text(os.path.join(H.FONT_DIR, "Montserrat-SemiBold.ttf"))
        self.xbold = H._Text(os.path.join(H.FONT_DIR, "Montserrat-ExtraBold.ttf"))   # captions, the title
        self.huds = {}
        self.clean = {}                  # tile -> (image without overlay, rect, y0, h43)
        self.desk = []                   # alerts sent to the desk, oldest first
        self.seen = set()
        self.anchor = {}                 # (tile, bag id) -> box where the bag was left
        self.board_rgba = cv2.imread(BOARD_PHOTO, cv2.IMREAD_UNCHANGED)
        self.layout()
        self.fin_layout()

    def px(self, v):
        return max(1, int(round(v * self.u)))

    # ------------------------------------------------------------- layout
    def layout(self):
        W, Hh = self.W, self.H
        g = self.g = self.px(10)
        if not self.portrait:                                      # 4:3
            self.cap_h = self.px(84)
            top = self.cap_h + g
            ch = Hh - top - g
            cw = ch * 4 // 3
            self.big = ((W - cw) // 2, top, cw, ch)                # act 1: the corridor
            tw = (W - 4 * g) // 3
            th = tw * 3 // 4
            self.rects = [(g + c * (tw + g), top + r * (th + g), tw, th)
                          for r in range(2) for c in range(3)]
            self.dash = (g, top + 2 * (th + g), W - g, Hh - g)
            self.hud_u = (0.62, 1.0)                               # overlay stroke scale (fine.py): tile, full
            self.tag_size, self.cap_size = 19, 40
        else:                                                      # 4:5 portrait
            self.cap_h = self.px(100)
            top = self.cap_h
            self.big = (0, top, W, W * 3 // 4)
            self.status_card = (g, top + W * 3 // 4 + g, W - g, Hh - g)
            desk_h = self.px(172)
            tw = (W - 3 * g) // 2                                  # full width; rows are
            th = (Hh - top - desk_h - 4 * g) // 3                  # cropped top and bottom
            self.rects = [(g + c * (tw + g), top + r * (th + g), tw, th)
                          for r in range(3) for c in range(2)]
            self.dash = (g, top + 3 * th + 3 * g, W - g, Hh - g)
            self.hud_u = (0.75, 1.1)
            self.tag_size, self.cap_size = 24, 46

    @staticmethod
    def norm(sc):
        """The app's scene with its boxes as [x, y, w, h] lists, as fine.draw_luggage reads them."""
        bx = lambda b: [b.x, b.y, b.w, b.h]                         # noqa: E731
        return {"people": [dict(p, box=bx(p["box"])) for p in sc["people"]],
                "bags": [dict(b, box=bx(b["box"])) for b in sc["bags"]],
                "links": [dict(l, owner_box=bx(l["owner_box"]), bag_box=bx(l["bag_box"])) for l in sc["links"]]}

    def overlay(self, clean, sc, s, chips=True):
        """The app's scene on a clean BGR frame, in the brand's overlay: bone ticks for people,
        azure for an owner and their bag, amber while the owner is away, the red box and the
        solid red chip once the alert has gone to the desk. s: stroke and label scale."""
        img = Image.fromarray(np.ascontiguousarray(clean[:, :, ::-1]))
        out = FN.draw_luggage(img, self.norm(sc), s=s * self.u, chips=chips)
        return np.ascontiguousarray(np.asarray(out)[:, :, ::-1])

    def tidy(self, i, sc):
        """Curation for display. People the frame edge cuts to a sliver are dropped (they
        read as glitches in a small tile). A left bag keeps the box it had when its owner
        walked off: the detector's box on a bag lying on a table jumps around (bag, then
        bag plus table edge); the logic already treats that as one bag, the drawing now
        does too."""
        bags = []
        for b in sc["bags"]:
            key = (i, b["id"])
            if b["state"] in ("unattended", "alert"):
                b = dict(b, box=self.anchor.setdefault(key, b["box"]))
            else:
                self.anchor.pop(key, None)
            bags.append(b)
        return dict(sc, bags=bags,
                    people=[p for p in sc["people"] if visible(p["box"]) >= 0.75],
                    links=[l for l in sc["links"] if visible(l["owner_box"]) >= 0.75])

    # ------------------------------------------------------------- drawing helpers
    def rect(self, img, x1, y1, x2, y2, rgb, t=-1):
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), bgr(rgb), t, cv2.LINE_8)

    def text_center(self, img, font, text, cx, base, size, rgb):
        font.put(img, text, cx - font.width(text, size) / 2, base, size, rgb)

    @staticmethod
    def paste(img, small, x, y):
        """Copy `small` into img at (x, y), clipped to img."""
        x, y = int(round(x)), int(round(y))
        h, w = small.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(img.shape[1], x + w), min(img.shape[0], y + h)
        if x2 > x1 and y2 > y1:
            img[y1:y2, x1:x2] = small[y1 - y:y2 - y, x1 - x:x2 - x]

    def photo(self, img, crop, x, y, w, h, box=None):
        """A snapshot: the image with a thin white border, the bag marked in red."""
        w, h = max(2, int(round(w))), max(2, int(round(h)))
        self.paste(img, cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA), x, y)
        if box is not None:
            u1, v1, u2, v2 = box
            self.rect(img, x + u1 * w, y + v1 * h, x + u2 * w, y + v2 * h, ALERT,
                      max(1, self.px(3 if w > self.px(200) else 2)))
        b = max(1, self.px(2))
        self.rect(img, x - b - 1, y - b - 1, x + w + b, y + h + b, BG, 1)
        self.rect(img, x - b, y - b, x + w + b - 1, y + h + b - 1, TK.HAZE, b)

    # ------------------------------------------------------------- one frame
    def render(self, k):
        T = k / FPS
        canvas = np.full((self.H, self.W, 3), bgr(BG), np.uint8)
        z = ease((T - ZOOM[0]) / (ZOOM[1] - ZOOM[0]))
        f_in = ease((T - FADE_IN[0]) / (FADE_IN[1] - FADE_IN[0]))
        states = []
        for i, tile in enumerate(self.tiles):
            tile.advance(tile.cfg["start"] + T)
            sc = self.tidy(i, tile.scene())
            states.append((tile.status(sc), sc))
        u_tile, u_big = self.hud_u
        if f_in > 0:
            for i in range(len(self.tiles)):
                if i != STAR:
                    st, sc = states[i]
                    self.draw_tile(canvas, i, self.rects[i], sc, st, T, f_in, u_tile, True)
        if self.portrait and f_in < 1:
            self.status_card_draw(canvas, states[STAR], 1 - f_in)
        if f_in > 0:
            self.dashboard(canvas, states, T, f_in)
        rect = tuple(int(round(lerp(a, b, z))) for a, b in zip(self.big, self.rects[STAR]))
        st, sc = states[STAR]
        self.draw_tile(canvas, STAR, rect, sc, st, T, 1.0, round(lerp(u_big, u_tile, z), 3),
                       z in (0.0, 1.0))
        self.track_alerts(states, T)
        self.snapshots(canvas, T)
        self.outro(canvas, states, T)
        self.caption(canvas, T)
        if T >= END:
            self.finale(canvas, states, T)
        return canvas

    def draw_tile(self, canvas, i, rect, sc, st, T, alpha, u, keep):
        x, y, w, h = rect
        tile = self.tiles[i]
        h43 = max(h, w * 3 // 4)                 # draw 4:3, then crop rows to the rect
        y0 = (h43 - h) // 2
        clean = cv2.resize(tile.crop_image(), (w, h43), interpolation=cv2.INTER_AREA)
        img = self.overlay(clean, sc, u)[y0:y0 + h]
        self.clean[i] = (clean[y0:y0 + h], rect, y0, h43)
        if alpha < 1:
            img = cv2.addWeighted(img, alpha, np.full_like(img, bgr(BG)), 1 - alpha, 0)
        canvas[y:y + h, x:x + w] = img
        self.chrome(canvas, i, rect, st, T, alpha)

    def chrome(self, canvas, i, rect, st, T, alpha):
        """The state frame round the tile and the camera tag (an ink plate, top left). A tile
        whose alert has gone to the desk gets a red frame, one with the owner away an amber
        one, so the eye finds the alerts first on the wall (Sam kept the v1 red frames,
        2026-12-15). Steady, no pulse; centred on the tile's edge, half in the gutter."""
        x, y, w, h = rect
        t, col = {"alert": (self.px(6), ALERT), "unattended": (self.px(4), WARN)}.get(st[0], (0, None))
        if t:
            self.rect(canvas, x - t // 2, y - t // 2, x + w + t // 2 - 1, y + h + t // 2 - 1, mix(BG, col, alpha), t)
        tile = self.tiles[i]
        size, pad = max(13, self.px(self.tag_size)), self.px(8)
        cap = self.bold.cap(size)
        w1 = self.bold.width(tile.cfg["cam"], size)
        w2 = self.semi.width(tile.cfg["name"], size)
        x0, y0 = x + self.px(8), y + self.px(8)
        self.rect(canvas, x0, y0, x0 + pad + w1 + self.px(8) + w2 + pad, y0 + cap + 2 * pad, BG)
        self.bold.put(canvas, tile.cfg["cam"], x0 + pad, y0 + pad + cap, size, mix(BG, TEXT, alpha))
        self.semi.put(canvas, tile.cfg["name"], x0 + pad + w1 + self.px(8), y0 + pad + cap, size,
                      mix(BG, TEXT_2, alpha))

    # ------------------------------------------------------------- alerts to the desk
    def track_alerts(self, states, T):
        for i, tile in enumerate(self.tiles):
            for t, e in tile.events:
                if e["event"] != "alert" or t < 0 or t > T or (i, t) in self.seen:
                    continue
                self.seen.add((i, t))
                bag = states[i][0][2]
                item = {"tile": i, "t": t, "go": t + SHOW, "crop": None, "src": None,
                        "bag": bag["box"] if bag else None}
                if not (i == STAR or T >= FADE_IN[1]) or bag is None:
                    item["go"] = T - FLY - WIPE  # not on screen: lands on the desk at once
                self.desk.append(item)

    def snapshot(self, i, b):
        """4:3 snapshot around the bag from the tile without overlay, and where it is."""
        clean, (x, y, w, h), y0, h43 = self.clean[i]
        bx, by, bw, bh = b.x * w, b.y * h43 - y0, b.w * w, b.h * h43
        rw = min(w, max(bw * 2.6, bh * 2.6 * 4 / 3, self.px(110)))
        rh = rw * 3 / 4
        if rh > h:
            rh, rw = h, h * 4 / 3
        x1 = min(max(0.0, bx + bw / 2 - rw / 2), w - rw)
        y1 = min(max(0.0, by + bh / 2 - rh / 2), h - rh)
        crop = clean[int(y1):int(y1 + rh), int(x1):int(x1 + rw)].copy()
        return crop, (x + x1, y + y1, rw, rh), self.mark_box(bx - x1, by - y1, bw, bh, rw, rh)

    @staticmethod
    def mark_box(bx, by, bw, bh, rw, rh, m=0.2):
        """The bag's box inside a snapshot (normalized), with a margin, kept inside."""
        return tuple(min(1.0, max(0.0, v)) for v in
                     ((bx - m * bw) / rw, (by - m * bh) / rh,
                      (bx + (1 + m) * bw) / rw, (by + (1 + m) * bh) / rh))

    def desk_rect(self):
        x1, y1, x2, y2 = self.dash
        if self.portrait:
            return self.dash
        pw = (x2 - x1 - 2 * self.g) // 3
        return x1 + 2 * (pw + self.g), y1, x2, y2

    def card_geom(self):
        """Card column inside the desk panel: x1, top, x2, bottom, card height, gap."""
        px1, py1, px2, py2 = self.desk_rect()
        pad = self.px(16)
        top = py1 + 2 * pad + self.bold.cap(max(13, self.px(21)))
        bottom = py2 - self.px(14)
        gap = self.px(8)
        n = 1 if self.portrait else 2
        return px1 + pad, top, px2 - pad, bottom, (bottom - top - (n - 1) * gap) // n, gap

    def thumb(self, card_h):
        """Snapshot slot in a card, relative to the card's top left: x, y, w, h."""
        tp = self.px(10)
        th = card_h - 2 * tp
        return tp, tp, th * 4 // 3, th

    def push(self, d, T):
        """How far a newer alert has pushed the cards below it down (0..1)."""
        return ease((T - d["go"] - FLASH) / (FLY - FLASH))

    def snapshots(self, canvas, T):
        cx1, top, _, _, card_h, _ = self.card_geom()
        tx, ty, tw, th = self.thumb(card_h)
        for d in self.desk:
            dt = T - d["go"]
            if not 0 <= dt < FLY:
                continue
            if d["crop"] is None and d["bag"] is not None:     # the shutter: take it now
                d["crop"], d["src"], d["box"] = self.snapshot(d["tile"], d["bag"])
                d["hires"] = self.tiles[d["tile"]].crop_image().copy()   # source pixels
            if d["crop"] is None:
                continue
            sx, sy, sw, sh = d["src"]
            f = ease((dt - FLASH) / (FLY - FLASH))
            x, y = lerp(sx, cx1 + tx, f), lerp(sy, top + ty, f)
            w, h = lerp(sw, tw, f), lerp(sh, th, f)
            self.photo(canvas, d["crop"], x, y, w, h, d["box"])
            if dt < FLASH:                                         # shutter flash
                a = 0.75 * (1 - dt / FLASH)
                x1, y1 = int(max(0, x)), int(max(0, y))
                x2, y2 = int(min(self.W, x + w)), int(min(self.H, y + h))
                roi = canvas[y1:y2, x1:x2]
                canvas[y1:y2, x1:x2] = cv2.addWeighted(roi, 1 - a, np.full_like(roi, 255), a, 0)

    # ------------------------------------------------------------- dashboard
    def dashboard(self, canvas, states, T, f_in):
        if f_in >= 1:
            self.panels(canvas, states, T)
            return
        x1, y1, x2, y2 = self.dash                                 # fade in, sliding up
        layer = canvas.copy()
        self.panels(layer, states, T)
        dy = int((1 - f_in) * self.px(40))
        src = layer[y1:y2 - dy, x1:x2]
        canvas[y1 + dy:y2, x1:x2] = cv2.addWeighted(src, f_in, canvas[y1 + dy:y2, x1:x2], 1 - f_in, 0)

    def panels(self, img, states, T):
        if self.portrait:
            self.desk_panel(img, states, T)
            return
        x1, y1, x2, y2 = self.dash
        pw = (x2 - x1 - 2 * self.g) // 3
        self.cameras_panel(img, (x1, y1, x1 + pw, y2), states, T)
        self.events_panel(img, (x1 + pw + self.g, y1, x1 + 2 * pw + self.g, y2), T)
        self.desk_panel(img, states, T)

    def header(self, img, panel, title, right=None):
        x1, y1, x2, _ = panel
        size = max(13, self.px(21))
        cap = self.bold.cap(size)
        pad = self.px(16)
        self.bold.put(img, title, x1 + pad, y1 + pad + cap, size, TEXT)
        if right:
            self.semi.put(img, right, x2 - pad - self.semi.width(right, size), y1 + pad + cap, size, TEXT_2)
        return y1 + 2 * pad + cap

    def cameras_panel(self, img, panel, states, T):
        x1, y1, x2, y2 = panel
        self.rect(img, x1, y1, x2, y2, PANEL)
        y = self.header(img, panel, "Cameras", clock(T))
        pad = self.px(16)
        row = (y2 - self.px(6) - y) / len(self.tiles)
        size = max(13, self.px(20))
        cap = self.semi.cap(size)
        sq = self.px(11)
        for i, tile in enumerate(self.tiles):
            state, secs, _ = states[i][0]
            col, text = {"alert": (ALERT, f"Unattended {H._mss(secs)}"),
                         "unattended": (WARN, f"Owner away {H._mss(secs)}"),
                         "clear": (OK, "All clear")}[state]
            base = int(y + i * row + row / 2 + cap / 2)
            self.rect(img, x1 + pad, base - cap // 2 - sq // 2, x1 + pad + sq, base - cap // 2 + sq // 2, col)
            self.bold.put(img, tile.cfg["cam"], x1 + pad + sq + self.px(10), base, size, TEXT)
            self.bold.put(img, text, x2 - pad - self.bold.width(text, size), base, size, col)

    def visible_events(self, T):
        """Events for the log: recent ones only, a repeat of the same kind collapsed."""
        out = []
        for i, tile in enumerate(self.tiles):
            last = {}
            for t, e in tile.events:
                if t > T or t < -2:
                    continue
                kind = e["event"]
                if kind in last and t - last[kind][0] < 12:
                    out.remove(last[kind][1])
                item = (t, i, e)
                out.append(item)
                last[kind] = (t, item)
        return sorted(out, key=lambda x: -x[0])

    def events_panel(self, img, panel, T):
        x1, y1, x2, y2 = panel
        self.rect(img, x1, y1, x2, y2, PANEL)
        y = self.header(img, panel, "Events")
        pad = self.px(16)
        size = max(13, self.px(20))
        cap = self.semi.cap(size)
        row = cap + self.px(19)
        n = max(1, int((y2 - y - self.px(4)) // row))
        for j, (t, i, e) in enumerate(self.visible_events(T)[:n]):
            text, col = EVENT_STYLE[e["event"]]
            base = int(y + j * row + row / 2 + cap / 2)
            self.rect(img, x1 + pad, base - cap - self.px(2), x1 + pad + self.px(5), base + self.px(3), col)
            xx = x1 + pad + self.px(15)
            self.semi.put(img, clock(t), xx, base, size, TEXT_2)
            xx += self.semi.width("00:00:00", size) + self.px(12)
            cam = self.tiles[i].cfg["cam"]
            self.bold.put(img, cam, xx, base, size, TEXT)
            xx += self.bold.width(cam, size) + self.px(10)
            self.semi.put(img, text, xx, base, size, col)

    def desk_panel(self, img, states, T):
        """The security desk: each alert arrives as a card with its snapshot."""
        panel = self.desk_rect()
        x1, y1, x2, y2 = panel
        self.rect(img, x1, y1, x2, y2, PANEL)
        self.header(img, panel, "Security desk", clock(T) if self.portrait else None)
        cx1, top, cx2, bottom, card_h, gap = self.card_geom()
        landed = [d for d in self.desk if T >= d["go"] + FLY]
        if not landed:
            size = max(18, self.px(40))
            cap = self.bold.cap(size)
            base = (top + bottom) // 2 + cap // 2 if self.portrait else top + self.px(14) + cap
            self.bold.put(img, "No alerts", cx1, base, size, TEXT_2)
            return
        area = img[top:bottom, cx1:cx2]          # a view: cards below the panel are clipped
        for k, d in enumerate(self.desk):
            if T < d["go"] + FLY:
                continue
            slot = sum(self.push(e, T) for e in self.desk[k + 1:])
            yl = int(round(slot * (card_h + gap)))
            if yl < area.shape[0]:
                self.card(area, yl, card_h, d, T, slot)

    def card(self, area, yl, card_h, d, T, slot):
        """One alert on the desk: a solid red card (ALERT_FILL, a 2 px ALERT frame) with the
        snapshot, "Unattended bag" and camera and time in bone. Every card stays solid, the
        newest on top (Sam: the alerts reported to the desk stay red, 2026-12-15)."""
        w = area.shape[1]
        saved = area[yl:yl + card_h].copy()
        self.rect(area, 0, yl, w - 1, yl + card_h - 1, ALERT_FILL)
        fr = max(1, self.px(2))                                    # the frame, inside the card's rows
        self.rect(area, fr // 2, yl + fr // 2, w - 1 - fr // 2, yl + card_h - 1 - fr // 2, ALERT, fr)
        tx, ty, tw, th = self.thumb(card_h)
        if d["crop"] is not None:
            self.photo(area, d["crop"], tx, yl + ty, tw, th, d.get("box"))
        tile = self.tiles[d["tile"]]
        big = max(15, self.px(32 if self.portrait else 24))
        small = max(12, self.px(23 if self.portrait else 18))
        capb, caps = self.bold.cap(big), self.semi.cap(small)
        gap = self.px(12)
        x = tx + tw + self.px(16)
        base1 = yl + (card_h - capb - gap - caps) // 2 + capb
        self.bold.put(area, "Unattended bag", x, base1, big, TEXT)
        self.semi.put(area, f"{tile.cfg['cam']} {tile.cfg['name']}  ·  {clock(d['t'])}", x,
                      base1 + gap + caps, small, TEXT)
        # unroll from the snapshot to the right as the card arrives
        f = ease_out((T - d["go"] - FLY) / WIPE)
        cut = int(tx + tw + self.px(4) + (w - tx - tw) * f)
        if cut < w:
            area[yl:yl + card_h][:, cut:] = saved[:, cut:]

    # ------------------------------------------------------------- outro: the desk's view
    def hero_rect(self):
        w, h = (self.px(1000), self.px(340)) if self.portrait else (self.px(1060), self.px(330))
        return (self.W - w) // 2, (self.H - h) // 2, w, h

    def fit(self, font, text, size, avail):
        while size > 12 and font.width(text, size) > avail:
            size -= 1
        return size

    def hero_card(self, d, secs):
        """The newest alert at full size: a closer snapshot, how long the owner has been
        gone, camera and time."""
        _, _, w, h = self.hero_rect()
        img = np.full((h, w, 3), bgr(TK.PETROL_LIT), np.uint8)
        pad = self.px(22)
        ph = h - 2 * pad
        pw = ph * 4 // 3
        frame, b = d["hires"], d["bag"]
        fh, fw = frame.shape[:2]
        cw = fw * 0.65                                             # 65 % of the view,
        ch = cw * 3 / 4                                            # around the bag
        x1 = min(max(0.0, (b.x + b.w / 2) * fw - cw / 2), fw - cw)
        y1 = min(max(0.0, (b.y + b.h / 2) * fh - ch / 2), fh - ch)
        crop = frame[int(y1):int(y1 + ch), int(x1):int(x1 + cw)]
        box = self.mark_box(b.x * fw - x1, b.y * fh - y1, b.w * fw, b.h * fh, cw, ch)
        self.photo(img, crop, pad, pad, pw, ph, box)
        tile = self.tiles[d["tile"]]
        lines = ["Unattended bag", f"Owner away {H._mss(secs)}",
                 f"{tile.cfg['cam']} {tile.cfg['name']}  ·  {clock(d['t'])}"]
        tx = pad + pw + self.px(34)
        avail = w - tx - pad
        cpx, cpy, fr = self.px(16), self.px(14), max(1, self.px(2))     # the one solid alert chip
        big = self.fit(self.bold, lines[0], max(20, self.px(52)), avail - 2 * cpx)
        mid = min(self.fit(self.semi, t, max(14, self.px(30)), avail) for t in lines[1:])
        capb, capm = self.bold.cap(big), self.semi.cap(mid)
        g1, g2 = self.px(28) + cpy, self.px(18)
        y = (h - (capb + cpy + g1 + capm + g2 + capm)) // 2 + cpy
        cw = self.bold.width(lines[0], big) + 2 * cpx
        self.rect(img, tx, y - cpy, tx + cw, y + capb + cpy, ALERT_FILL)
        self.rect(img, tx, y - cpy, tx + cw, y + capb + cpy, ALERT, fr)
        self.bold.put(img, lines[0], tx + cpx, y + capb, big, TEXT)
        self.semi.put(img, lines[1], tx, y + capb + g1 + capm, mid, TEXT)
        self.semi.put(img, lines[2], tx, y + capb + g1 + 2 * capm + g2, mid, TEXT_2)
        return img

    def outro(self, canvas, states, T):
        """The corridor's alert card grows from the desk panel to the middle of the
        screen while the wall dims: the story's bag, as the security desk receives it."""
        e = ease((T - OUT[0]) / (OUT[1] - OUT[0]))
        if e <= 0 or not self.desk or self.desk[-1].get("hires") is None:
            return
        d = self.desk[-1]
        canvas[:] = cv2.addWeighted(canvas, 1 - 0.72 * e, np.full_like(canvas, bgr(BG)), 0.72 * e, 0)
        card = self.hero_card(d, states[d["tile"]][0][1])
        cx1, top, cx2, _, card_h, _ = self.card_geom()
        hx, hy, hw, hh = self.hero_rect()
        x, y = int(round(lerp(cx1, hx, e))), int(round(lerp(top, hy, e)))
        w, h = int(round(lerp(cx2 - cx1, hw, e))), int(round(lerp(card_h, hh, e)))
        if (w, h) != (hw, hh):
            card = cv2.resize(card, (w, h), interpolation=cv2.INTER_AREA)
        a = min(1.0, e / 0.25)                                     # cross-fade from the small card
        roi = canvas[y:y + h, x:x + w]
        canvas[y:y + h, x:x + w] = cv2.addWeighted(card[:roi.shape[0], :roi.shape[1]], a, roi, 1 - a, 0)

    # ------------------------------------------------------------- act 1 status (portrait)
    def status_card_draw(self, canvas, state_scene, alpha):
        x1, y1, x2, y2 = self.status_card
        (state, secs, _), sc = state_scene
        self.rect(canvas, x1, y1, x2, y2, mix(BG, PANEL, alpha))
        if state == "alert":
            text, col = f"Unattended {H._mss(secs)}", ALERT
        elif state == "unattended":
            text, col = f"Owner away {H._mss(secs)}", WARN
        elif any(b["state"] == "attended" for b in sc["bags"]):
            text, col = "Bag with its owner", TEXT
        else:
            text, col = "All clear", OK
        small, big = max(13, self.px(28)), max(20, self.px(80))
        caps, capb = self.semi.cap(small), self.bold.cap(big)
        seg_h, g1, g2 = self.px(16), self.px(40), self.px(48)
        block = caps + g1 + capb + g2 + seg_h
        y = y1 + (y2 - y1 - block) // 2
        cx = (x1 + x2) / 2
        self.text_center(canvas, self.semi, "CAM 05  Corridor", cx, y + caps, small, mix(BG, TEXT_2, alpha))
        base = y + caps + g1 + capb
        self.text_center(canvas, self.bold, text, cx, base, big, mix(BG, col, alpha))
        # the alert timer: ten segments, one per second the owner is away
        n, gap, m = 10, self.px(10), self.px(90)
        bw = (x2 - x1 - 2 * m - (n - 1) * gap) / n
        by = base + g2
        filled = n if state == "alert" else int(min(n, secs)) if state == "unattended" else 0
        on = ALERT if state == "alert" else WARN
        for j in range(n):
            sx = x1 + m + j * (bw + gap)
            self.rect(canvas, sx, by, sx + bw, by + seg_h, mix(BG, on if j < filled else LINE, alpha))

    def title(self, img, base, size):
        """The finale's title, centred, its key word in copper."""
        head = TITLE[:TITLE.index(TITLE_KEY)]
        x = self.W / 2 - self.xbold.width(TITLE, size) / 2
        self.xbold.put(img, head, x, base, size, TEXT)
        self.xbold.put(img, TITLE_KEY, x + self.xbold.width(head, size), base, size, COPPER)

    # ------------------------------------------------------------- captions
    def caption(self, canvas, T):
        for t0, t1, text in CAPTIONS:
            if t0 <= T <= t1:
                a = min(ease((T - t0) / 0.3) if t0 > 0 else 1.0, ease((t1 - T) / 0.3))
                size = self.fit(self.xbold, text, max(18, self.px(self.cap_size)), self.W - 2 * self.px(40))
                base = (self.cap_h + self.xbold.cap(size)) // 2
                self.text_center(canvas, self.xbold, text, self.W / 2, base, size, mix(BG, TEXT, a))

    # ------------------------------------------------------------- finale: how it works
    def fin_layout(self):
        """Where the diagram goes. Landscape: cameras and screen down the left, the board
        in the middle, the security desk on the right. Portrait: cameras across the top,
        the board, then the screen and the desk side by side. Inside the board, two lanes:
        the video on the left, with the board's photo and name in the stretch the video
        skips, and the AI path on the right."""
        px = self.px
        F = self.fl = {}
        if not self.portrait:
            F["title"] = (px(84), px(54))                          # baseline, size
            F["sz"] = dict(head=px(24), name=px(26), what=px(20), chip=px(15), card1=px(19),
                           card2=px(16), board1=px(24), board2=px(20), rail=px(16))
            bx1, by1 = px(352), px(128)
            lanes, lane_gap, pad_x, pad_y = (px(304), px(392)), px(44), px(22), px(26)
            row_h, row_gap = px(100), px(53)
        else:
            F["title"] = (px(80), px(54))
            F["sz"] = dict(head=px(26), name=px(30), what=px(22), chip=px(17), card1=px(18),
                           card2=px(15), board1=px(30), board2=px(24), rail=px(18))
            bx1, by1 = px(24), px(312)
            lanes, lane_gap, pad_x, pad_y = (px(400), px(540)), px(44), px(24), px(26)
            row_h, row_gap = px(80), px(32)
        sz = F["sz"]
        nh = px(14) + self.bold.cap(sz["head"]) + px(14)           # a box's title block
        lx = (bx1 + pad_x, bx1 + pad_x + lanes[0] + lane_gap)      # the lanes' left edges
        C = F["cards"] = {}
        for k, (lane, row) in SLOT.items():
            y1 = by1 + pad_y + row * (row_h + row_gap)
            C[k] = (lx[lane], y1, lx[lane] + lanes[lane], y1 + row_h)
        bx2, by2 = C["msg"][2] + pad_x, C["enc"][3] + pad_y
        F["board"] = (bx1, by1, bx2, by2)
        mid = lambda r: ((r[0] + r[2]) // 2, (r[1] + r[3]) // 2)   # noqa: E731
        F["links"] = []                                            # across a row, or down a lane
        for a, b in LINKS:
            ra, rb = C[a], C[b]
            if SLOT[a][1] == SLOT[b][1]:
                y = mid(ra)[1]
                pts = [(ra[2], y), (rb[0], y)] if ra[0] < rb[0] else [(ra[0], y), (rb[2], y)]
            else:
                x = mid(ra)[0]
                pts = [(x, ra[3]), (x, rb[1])]
            F["links"].append((a, b, pts))
        rx = C["dec"][0] + px(22)                                  # the video's own path
        F["rail"] = [(rx, C["dec"][3]), (rx, C["mix"][1])]
        F["rail_label"] = (rx + px(12), C["dec"][3] + px(12) + self.semi.cap(sz["rail"]))
        # the board's photo and name, beside the video's path
        ix1, ix2 = rx + px(30), C["dec"][2]
        iy1, iy2 = F["rail_label"][1] + px(16), C["mix"][1] - px(16)
        F["ident"] = (ix1, iy1, ix2, iy2)
        h0, w0 = self.board_rgba.shape[:2]
        text_h = px(20) + self.bold.cap(sz["board1"]) + px(14) + self.semi.cap(sz["board2"])
        pw = min(int((ix2 - ix1) * 0.86), int((iy2 - iy1 - text_h) * 0.85 * w0 / h0))
        self.board_small = cv2.resize(self.board_rgba, (pw, int(round(pw * h0 / w0))),
                                      interpolation=cv2.INTER_AREA)
        g = px(10)
        if not self.portrait:
            # cameras top left, the screen bottom left, the desk down the right
            cx1, cx2 = px(24), bx1 - px(28)
            tw = (cx2 - cx1 - 2 * px(14) - g) // 2
            th = tw * 3 // 4
            F["cams"] = (cx1, by1, cx2, by1 + nh + 3 * th + 2 * g + px(14))
            F["slots"] = [(cx1 + px(14) + (i % 2) * (tw + g), by1 + nh + (i // 2) * (th + g), tw, th)
                          for i in range(6)]
            y = mid(C["dec"])[1]
            F["in"] = [(cx2, y), (C["dec"][0], y)]
            vw = cx2 - cx1 - 2 * px(14)
            vh = vw * 3 // 4
            F["screen"] = (cx1, by2 - nh - vh - px(14), cx2, by2)
            F["video"] = (cx1 + px(14), by2 - px(14) - vh, vw, vh)
            y = mid(C["enc"])[1]
            F["to_screen"] = [(C["enc"][0], y), (cx2, y)]
            dx1, dx2 = bx2 + px(30), self.W - px(24)
            cw = dx2 - dx1 - 2 * px(14)
            card_h, cg = self.card_height(cw), px(12)
            dh = nh + 3 * card_h + 2 * cg + px(14)
            F["desk"] = (dx1, by2 - dh, dx2, by2)
            F["dcards"] = [(dx1 + px(14), by2 - dh + nh + k * (card_h + cg),
                            dx2 - px(14), by2 - dh + nh + k * (card_h + cg) + card_h) for k in range(3)]
            y = mid(C["msg"])[1]
            F["to_desk"] = [(C["msg"][2], y), (dx1, y)]
        else:
            # cameras across the top; the screen under the video lane, the desk beside it
            cx1, cx2, cy1 = px(24), self.W - px(24), px(104)
            tw = (cx2 - cx1 - 2 * px(14) - 5 * g) // 6
            th = tw * 3 // 4
            F["cams"] = (cx1, cy1, cx2, cy1 + nh + th + px(14))
            F["slots"] = [(cx1 + px(14) + i * (tw + g), cy1 + nh, tw, th) for i in range(6)]
            x = mid(C["dec"])[0]
            F["in"] = [(x, F["cams"][3]), (x, C["dec"][1])]
            oy = by2 + px(30)                                      # the outputs' top
            dx1, dx2 = px(362), self.W - px(24)
            cg = px(10)
            cw = (dx2 - dx1 - 2 * px(14) - 2 * cg) // 3
            card_h = self.card_height(cw)
            dh = nh + card_h + px(14)
            F["desk"] = (dx1, oy, dx2, oy + dh)
            F["dcards"] = [(dx1 + px(14) + k * (cw + cg), oy + nh, dx1 + px(14) + k * (cw + cg) + cw,
                            oy + nh + card_h) for k in range(3)]
            x = mid(C["msg"])[0]
            F["to_desk"] = [(x, C["msg"][3]), (x, oy)]
            vh = card_h
            vw = vh * 4 // 3
            F["screen"] = (cx1, oy, cx1 + vw + 2 * px(14), oy + dh)
            F["video"] = (cx1 + px(14), oy + nh, vw, vh)
            x = mid(C["enc"])[0]
            F["to_screen"] = [(x, C["enc"][3]), (x, oy)]

    def card_height(self, cw):
        """A desk card's height for its width: the snapshot on top (4:3), two lines below."""
        sz = self.fl["sz"]
        tp = self.px(8)
        return tp + (cw - 2 * tp) * 3 // 4 + self.px(10) + self.bold.cap(sz["card1"]) + \
            self.px(9) + self.semi.cap(sz["card2"]) + self.px(12)

    # helpers -------------------------------------------------------------------
    def faded(self, img, rect, a, draw):
        """draw(img) at full strength, then blend the rect with what was there by a."""
        if a <= 0:
            return
        if a >= 1:
            draw(img)
            return
        x1, y1 = max(0, int(rect[0])), max(0, int(rect[1]))
        x2, y2 = min(self.W, int(rect[2]) + 1), min(self.H, int(rect[3]) + 1)
        before = img[y1:y2, x1:x2].copy()
        draw(img)
        img[y1:y2, x1:x2] = cv2.addWeighted(img[y1:y2, x1:x2], a, before, 1 - a, 0)

    def paste_rgba(self, img, rgba, x, y):
        h, w = rgba.shape[:2]
        roi = img[y:y + h, x:x + w]
        al = rgba[:, :, 3:4].astype(np.float32) / 255.0
        roi[:] = (rgba[:, :, :3] * al + roi * (1 - al)).astype(np.uint8)

    @staticmethod
    def fill(src, w, h):
        """src cropped to the w:h aspect around its centre, resized to w x h."""
        sh, sw = src.shape[:2]
        if sw * h > sh * w:
            cw = sh * w / h
            src = src[:, int((sw - cw) / 2):int((sw + cw) / 2)]
        else:
            ch = sw * h / w
            src = src[int((sh - ch) / 2):int((sh + ch) / 2)]
        return cv2.resize(src, (max(1, int(w)), max(1, int(h))), interpolation=cv2.INTER_AREA)

    @staticmethod
    def along(pts, f):
        """Point at fraction f of a polyline's length."""
        segs = [(p, q, math.dist(p, q)) for p, q in zip(pts, pts[1:])]
        left = f * sum(s[2] for s in segs)
        for p, q, d in segs:
            if left <= d or (p, q, d) == segs[-1]:
                k = 0 if d == 0 else min(1.0, left / d)
                return p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k
            left -= d
        return pts[-1]

    def arrow(self, img, pts, f, col, head=13):
        """A polyline drawn up to fraction f; its head once complete. The line stops at
        the head's base, so its thick end never shows past the tip."""
        if f <= 0:
            return
        t = max(1, self.px(3))
        s = self.px(head)
        back = s * math.cos(0.45) - 1                              # tip to the head's base
        segs = list(zip(pts, pts[1:]))
        total = sum(math.dist(p, q) for p, q in segs)
        left = min(f * total, total - back)
        for p, q in segs:
            d = math.dist(p, q)
            k = min(1.0, left / d) if d else 1.0
            e = (p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k)
            cv2.line(img, (int(round(p[0])), int(round(p[1]))), (int(round(e[0])), int(round(e[1]))),
                     bgr(col), t, cv2.LINE_AA)
            left -= d
            if left <= 0:
                break
        if f >= 1:
            (x0, y0), (x1, y1) = pts[-2], pts[-1]
            ang = math.atan2(y1 - y0, x1 - x0)
            tri = [(x1, y1),
                   (x1 - s * math.cos(ang - 0.45), y1 - s * math.sin(ang - 0.45)),
                   (x1 - s * math.cos(ang + 0.45), y1 - s * math.sin(ang + 0.45))]
            sh = 4                                                 # sub-pixel corners
            cv2.fillPoly(img, [np.array([(round(x * 16), round(y * 16)) for x, y in tri], np.int32)],
                         bgr(col), cv2.LINE_AA, shift=sh)

    def dot(self, img, pts, f, col, scale=1.0):
        for j, (df, s) in enumerate(((0.0, 12), (0.07, 9), (0.14, 6))):   # dot and its trail
            s *= scale
            if f - df < 0:
                continue
            x, y = self.along(pts, f - df)
            r = self.px(s) // 2
            c = col if j == 0 else mix(BG, col, 0.55 - 0.2 * j)
            self.rect(img, x - r, y - r, x + r, y + r, c)

    def glow(self, T, t_on, hold=STEP, fade=0.5):
        """1 while a run passes (t_on after each run's start), then fading out."""
        best = 0.0
        for c in CHASES:
            x = T - (END + c + t_on)
            if 0 <= x < hold:
                return 1.0
            if hold <= x < hold + fade:
                best = max(best, 1 - (x - hold) / fade)
        return best

    def runs(self, T, t0, t1):
        """Progress 0..1 of a hop between t0 and t1 of whichever run is on, else None."""
        for c in CHASES:
            x = T - (END + c)
            if t0 <= x < t1:
                return (x - t0) / (t1 - t0)
        return None

    # parts ---------------------------------------------------------------------
    def node_box(self, img, rect, title, border=LINE, bw=None):
        x1, y1, x2, y2 = rect
        self.rect(img, x1, y1, x2, y2, PANEL)
        self.rect(img, x1, y1, x2, y2, border, bw or max(1, self.px(2)))
        s = self.fl["sz"]["head"]
        self.bold.put(img, title, x1 + self.px(14), y1 + self.px(14) + self.bold.cap(s), s, TEXT)

    def board(self, img):
        """The board's box, and beside the video's path: Qualcomm's photo of the board,
        its name, and the SDK the pipeline is built from."""
        x1, y1, x2, y2 = self.fl["board"]
        sz = self.fl["sz"]
        self.rect(img, x1, y1, x2, y2, PANEL)
        self.rect(img, x1, y1, x2, y2, LINE, max(1, self.px(2)))
        ix1, iy1, ix2, iy2 = self.fl["ident"]
        ph, pw = self.board_small.shape[:2]
        b1 = self.fit(self.bold, "Dragonwing IQ-9075", sz["board1"], ix2 - ix1)
        b2 = sz["board2"]
        c1, c2, g0, g1 = self.bold.cap(sz["board1"]), self.semi.cap(b2), self.px(20), self.px(14)
        top = (iy1 + iy2 - (ph + g0 + c1 + g1 + c2)) // 2
        cx = (ix1 + ix2) // 2
        self.paste_rgba(img, self.board_small, cx - pw // 2, top)
        base = top + ph + g0 + c1
        self.text_center(img, self.bold, "Dragonwing IQ-9075", cx, base, b1, TEXT)
        self.text_center(img, self.semi, "Qualcomm IMSDK", cx, base + g1 + c2, b2, TEXT_2)

    def chip(self, img, unit, x2, cy, glow):
        """Where a step runs (CODEC, GPU, NPU, CPU), right-aligned at x2; blue while lit."""
        cs = self.fl["sz"]["chip"]
        capc, cpx, cpy = self.bold.cap(cs), self.px(8), self.px(6)
        cw, ch = self.bold.width(unit, cs) + 2 * cpx, capc + 2 * cpy
        cy1 = cy - ch // 2
        self.rect(img, x2 - cw, cy1, x2, cy1 + ch, mix(CHIP_FILL, GLOW_FILL, glow))
        self.bold.put(img, unit, x2 - cw + cpx, cy1 + cpy + capc, cs, TEXT)
        return cw

    def element(self, img, k, glow):
        """One element: its name and where it runs, then what it does. The IMSDK elements
        are plain petrol cards; our Python's name is copper, with a copper rule as long as the
        name along the card's top edge (brand v4: the reader's code)."""
        x1, y1, x2, y2 = self.fl["cards"][k]
        sz = self.fl["sz"]
        name, what, unit, _ = CARDS[k]
        bw = max(1, self.px(2))
        if k == "py":
            self.rect(img, x1, y1, x2, y2, mix(OURS_FILL, OURS_GLOW, glow))
        else:
            self.rect(img, x1, y1, x2, y2, mix(CARD_FILL, GLOW_FILL, glow))
        if glow > 0:
            self.rect(img, x1, y1, x2, y2, mix(CARD_FILL, TEXT, glow), bw)
        ip = self.px(18)
        ns, ws = sz["name"], sz["what"]
        capn, capw, g = self.bold.cap(ns), self.semi.cap(ws), self.px(12)
        base = (y1 + y2) // 2 - (capn + g + capw) // 2 + capn
        cw = self.chip(img, unit, x2 - ip, base - capn // 2, glow) + self.px(12) if unit else 0
        tx = x1 + ip
        fs = self.fit(self.bold, name, ns, x2 - ip - cw - tx)
        self.bold.put(img, name, tx, base, fs, COPPER if k == "py" else TEXT)
        if k == "py":
            self.rect(img, tx, y1, tx + self.bold.width(name, fs), y1 + max(2, self.px(3)) - 1, COPPER)
        self.semi.put(img, what, tx, base + g + capw, self.fit(self.semi, what, ws, x2 - ip - tx),
                      mix(TEXT_2, TEXT, 0.6 * glow))

    def mini_card(self, img, rect, d, flash=0.0):
        """An alert as the desk keeps it: the snapshot, then what and where."""
        x1, y1, x2, y2 = rect
        sz = self.fl["sz"]
        self.rect(img, x1, y1, x2 - 1, y2 - 1, ALERT_FILL)                  # solid red, as on the wall's desk
        fr = max(1, self.px(2))
        self.rect(img, x1 + fr // 2, y1 + fr // 2, x2 - 1 - fr // 2, y2 - 1 - fr // 2, mix(ALERT, TEXT, 0.6 * flash), fr)
        tp = self.px(8)
        tw = x2 - x1 - 2 * tp
        th = tw * 3 // 4
        if d.get("crop") is not None:
            self.photo(img, d["crop"], x1 + tp, y1 + tp, tw, th, d.get("box"))
        tile = self.tiles[d["tile"]]
        line2 = f"{tile.cfg['cam']} {tile.cfg['name']}"
        tx = x1 + self.px(10)
        avail = x2 - self.px(10) - tx
        base = y1 + tp + th + self.px(10) + self.bold.cap(sz["card1"])
        self.bold.put(img, "Unattended bag", tx, base,
                      self.fit(self.bold, "Unattended bag", sz["card1"], avail), TEXT)
        self.semi.put(img, line2, tx, base + self.px(9) + self.semi.cap(sz["card2"]),
                      self.fit(self.semi, line2, sz["card2"], avail), TEXT)

    def screen(self, img, states, flash):
        F = self.fl
        self.node_box(img, F["screen"], "Screen or MP4", mix(LINE, TEXT, flash))
        vx, vy, vw, vh = F["video"]
        tile = self.tiles[STAR]
        clean = cv2.resize(tile.crop_image(), (vw, vh), interpolation=cv2.INTER_AREA)
        img[vy:vy + vh, vx:vx + vw] = self.overlay(clean, states[STAR][1], round(vw / 640, 2))

    def finale(self, canvas, states, T):
        """The wall shrinks into a "Cameras" box, the alert card into the "Security desk",
        and the board appears with the IMSDK pipeline that runs on it: each element, what
        it does, and where it runs. Then a frame runs through it, twice: down the AI lane
        and straight down the video lane, the alert out to the desk and the video out to
        the screen."""
        t = T - END
        F = self.fl
        C = F["cards"]
        a_bg = ease(t / 0.45)                                      # the wall and card fade...
        canvas[:] = cv2.addWeighted(canvas, 1 - a_bg, np.full_like(canvas, bgr(BG)), a_bg, 0)
        e = ease(t / F_MORPH)                                      # ...as copies fly away
        nodes_a = ease((t - 0.45) / 0.45)
        links_f = ease((t - F_LINKS[0]) / (F_LINKS[1] - F_LINKS[0]))
        hop = lambda h: STEP * h                                   # noqa: E731

        # the title
        base, size = F["title"]
        tw = self.xbold.width(TITLE, size)
        self.faded(canvas, (self.W / 2 - tw / 2 - 4, base - self.bold.cap(size) - 20, self.W / 2 + tw / 2 + 4,
                            base + self.px(20)), ease((t - F_TITLE[0]) / (F_TITLE[1] - F_TITLE[0])),
                   lambda img: self.title(img, base, size))

        # boxes: cameras, desk, the board
        self.faded(canvas, F["cams"], nodes_a, lambda img: self.node_box(img, F["cams"], "Cameras"))
        desk_glow = self.glow(T, hop(H_DESK[1]), hold=0.15)
        self.faded(canvas, F["desk"], nodes_a,
                   lambda img: self.node_box(img, F["desk"], "Security desk", mix(LINE, ALERT, desk_glow),
                                             self.px(2 + 2 * desk_glow)))
        self.faded(canvas, F["board"], ease((t - F_BOARD[0]) / (F_BOARD[1] - F_BOARD[0])),
                   lambda img: self.board(img))

        # the video lane: from the decoder straight down to the composer
        rail_f = ease((t - F_RAIL[0]) / (F_RAIL[1] - F_RAIL[0]))
        rail_g = self.glow(T, hop(H_RAIL[0]), hold=hop(H_RAIL[1] - H_RAIL[0]))
        self.arrow(canvas, F["rail"], rail_f, mix(ARROW, TEXT, rail_g), head=11)
        lx, ly = F["rail_label"]
        rs = F["sz"]["rail"]
        self.faded(canvas, (lx, ly - self.semi.cap(rs) - 4, lx + self.semi.width("video", rs) + 4, ly + 6), rail_f,
                   lambda img: self.semi.put(img, "video", lx, ly, rs, mix(TEXT_2, TEXT, rail_g)))

        # the pipeline's cards, and the links between them
        for j, k in enumerate(ORDER):
            a = ease((t - F_CARD - j * F_CARD_DT) / 0.3)
            g = self.glow(T, hop(CARDS[k][3]))
            self.faded(canvas, C[k], a, lambda img, k=k, g=g: self.element(img, k, g))
        for a_, b_, pts in F["links"]:
            la = ease((t - F_CARD - ORDER.index(b_) * F_CARD_DT) / 0.3)
            col = mix(ARROW, TEXT, self.glow(T, hop(CARDS[a_][3] + 0.6), hold=hop(0.6)))
            self.arrow(canvas, pts, la, col, head=10)
        self.faded(canvas, F["screen"], links_f,
                   lambda img: self.screen(img, states, self.glow(T, hop(H_SCREEN[1]), hold=0.15)))

        # arrows in and out, and the data running along them
        self.arrow(canvas, F["in"], links_f, mix(ARROW, TEXT, self.glow(T, 0.0, hold=STEP)))
        self.arrow(canvas, F["to_desk"], links_f,
                   mix(ARROW, ALERT, self.glow(T, hop(H_DESK[0]), hold=hop(H_DESK[1] - H_DESK[0]))))
        self.arrow(canvas, F["to_screen"], links_f,
                   mix(ARROW, TEXT, self.glow(T, hop(H_SCREEN[0]), hold=hop(H_SCREEN[1] - H_SCREEN[0]))))
        for pts, (h0, h1), col, sc in ((F["in"], (0.0, 1.0), TEXT, 1.0),
                                       (F["rail"], H_RAIL, TEXT, 0.8),
                                       (F["to_desk"], H_DESK, ALERT, 1.0),
                                       (F["to_screen"], H_SCREEN, TEXT, 1.0)):
            f = self.runs(T, hop(h0), hop(h1))
            if f is not None:
                self.dot(canvas, pts, f, col, sc)

        # the six feeds fly into the cameras box (the outro dimmed them to 28 %)
        for i, tile in enumerate(self.tiles):
            sx, sy, sw, sh = self.rects[i]
            dx, dy, dw, dh = F["slots"][i]
            x, y = lerp(sx, dx, e), lerp(sy, dy, e)
            w, h = lerp(sw, dw, e), lerp(sh, dh, e)
            img = self.fill(tile.crop_image(), w, h)
            k = lerp(0.28, 0.92, e)
            img = cv2.addWeighted(img, k, np.full_like(img, bgr(BG)), 1 - k, 0)
            self.paste(canvas, img, x, y)
            if e >= 1:                   # each feed in a hairline; the alerts show on the desk, not as tile frames
                self.rect(canvas, dx, dy, dx + dw - 1, dy + dh - 1, mix(BG, LINE, nodes_a), 1)

        # alert cards on the desk, newest first. The corridor's big card shrinks onto the
        # first slot, keeping its shape, and gives way to the desk's card as it lands.
        landed = [d for d in reversed(self.desk) if d.get("crop") is not None][:3]
        slots = F["dcards"]
        for k, d in enumerate(landed[1:], 1):
            ca = ease((t - 0.55 - 0.1 * k) / 0.4)
            self.faded(canvas, slots[k], ca, lambda img, k=k, d=d: self.mini_card(img, slots[k], d))
        if not landed:
            return
        d = landed[0]
        if e >= 1 or d.get("hires") is None:
            self.mini_card(canvas, slots[0], d, desk_glow)
            return
        xf = ease((e - 0.5) / 0.5)
        self.faded(canvas, slots[0], xf, lambda img: self.mini_card(img, slots[0], d))
        hx, hy, hw, hh = self.hero_rect()
        x1, y1, x2, y2 = slots[0]
        w = int(round(lerp(hw, x2 - x1, e)))
        h = int(round(lerp(hh, (x2 - x1) * hh / hw, e)))
        x = int(round(lerp(hx + hw / 2, (x1 + x2) / 2, e) - w / 2))
        y = int(round(lerp(hy + hh / 2, (y1 + y2) / 2, e) - h / 2))
        card = cv2.resize(self.hero_card(d, states[d["tile"]][0][1]), (w, h), interpolation=cv2.INTER_AREA)
        roi = canvas[y:y + h, x:x + w]
        canvas[y:y + h, x:x + w] = cv2.addWeighted(card[:roi.shape[0], :roi.shape[1]], 1 - xf, roi, xf, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", default="1440x1080")
    ap.add_argument("--out", default="hero.mp4")
    ap.add_argument("--preview", type=float, nargs="*", help="render stills at these times (s)")
    ap.add_argument("--aboda", default=os.path.expanduser("~/Datasets/ABODA-master"))
    ap.add_argument("--logs", default=os.path.join(ROOT, "results", "hero_tracks"))
    a = ap.parse_args()
    W, Hh = (int(v) for v in a.size.split("x"))
    hero = Hero(W, Hh, a.aboda, a.logs)
    n = int(DURATION * FPS)
    if a.preview is not None:
        want = sorted(int(round(t * FPS)) for t in a.preview)
        stem = os.path.splitext(a.out)[0]
        for k in range(n):
            img = hero.render(k)
            if want and k == want[0]:
                path = f"{stem}_{k / FPS:04.1f}s.png"
                cv2.imwrite(path, img)
                print(path)
                want.pop(0)
            if not want:
                break
        return
    # x264 through ffmpeg (FFMPEG from offload, else the one on PATH), near-lossless: render_video.py
    # encodes the published cuts from this file; 4 threads, so a render beside another stays gentle
    enc = subprocess.Popen([os.environ.get("FFMPEG", "ffmpeg"), "-v", "error", "-y", "-f", "rawvideo",
                            "-pix_fmt", "bgr24", "-s", f"{W}x{Hh}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                            "-preset", "medium", "-crf", "14", "-threads", "4", "-pix_fmt", "yuv420p", a.out],
                           stdin=subprocess.PIPE)
    for k in range(n):
        enc.stdin.write(hero.render(k).tobytes())
    enc.stdin.close()
    if enc.wait():
        sys.exit("ffmpeg failed")
    print(a.out, f"{n} frames")


if __name__ == "__main__":
    main()
