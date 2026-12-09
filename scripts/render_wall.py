#!/usr/bin/env python3
"""Render the plain multi-camera wall that the hero clip (render_hero.py) builds on: six
cameras in a grid, every one running the luggage logic, and a dashboard that reports what
happens. Landscape sizes only.

An illustration, made offline. Each tile plays an ABODA clip; the boxes and states come
from the board's recorded tracker output (luggage_app.py --log) replayed through the
same logic (luggage.py), from the start of the clip so the state at the window is real.
Per tile, a curation step removes detections that would only distract (bags in the busy
"all clear" scenes, a stray box); nothing is added. The tiles' windows are picked so
the alerts arrive one after another.

    python3 render_wall.py --size 1440x1080 --out wall_4x3.mp4
    python3 render_wall.py --size 1350x1080 --out wall_5x4.mp4
    python3 render_wall.py --size 1440x1080 --preview 0 3 6 9    # PNG stills
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hud as H  # noqa: E402
from imsdk_meta import Box, Frame  # noqa: E402
from luggage import Config, LuggageMonitor  # noqa: E402
from replay import load_frames  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
FPS = 30
DURATION = 10.0
CLOCK0 = 8 * 3600 + 42 * 60          # the wall's clock at the start of the window

# Six cameras. start = where the 10 s window begins in the clip (s). bags = region where
# bag detections count (normalized x1, y1, x2, y2 of the source frame), or None to drop
# all bag detections (the calm scenes). crop = 4:3 region of the source (x, y, w, h px);
# default: the centre at full height (drops letterbox bars and on-screen text).
TILES = [
    dict(cam="CAM 01", name="Room B", clip=10, start=53.1, bags=(0.05, 0.25, 0.45, 0.60)),
    dict(cam="CAM 02", name="Sidewalk", clip=2, start=31.0, bags=None),
    dict(cam="CAM 03", name="Room A", clip=9, start=42.8, bags=(0.45, 0.15, 0.75, 0.50)),
    dict(cam="CAM 04", name="Concourse", clip=11, start=60.0, bags=None, crop=(0, 24, 608, 456)),
    dict(cam="CAM 05", name="Corridor", clip=1, start=39.5, bags=(0.10, 0.55, 0.40, 0.85),
         crop=(16, 60, 480, 360)),
    dict(cam="CAM 06", name="Lobby", clip=5, start=2.0, bags=None),
]

PEOPLE, BAGS = {"person"}, {"backpack", "handbag", "suitcase"}

BG = (10, 11, 13)                    # page background, RGB
LINE = H.LINE
EVENT_STYLE = {                       # event -> (text, colour)
    "bag_set_down": ("Bag set down", H.BLUE_LINE),
    "owner_away": ("Owner away", H.AMBER),
    "alert": ("Unattended bag", H.RED),
    "cleared": ("Owner back", H.GREEN),
    "owner_back": ("Owner back", H.GREEN),
}


def bgr(rgb):
    return (rgb[2], rgb[1], rgb[0])


def clock(secs: float) -> str:
    s = int(CLOCK0 + secs) % 86400
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


class Tile:
    """One camera: video, tracker log, logic, curation, crop to 4:3."""

    def __init__(self, cfg, aboda_dir, logs_dir):
        self.cfg = cfg
        self.cap = cv2.VideoCapture(os.path.join(aboda_dir, f"video{cfg['clip']}.avi"))
        self.src_fps = self.cap.get(cv2.CAP_PROP_FPS) or 29.97
        self.sw = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.sh = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        default = ((self.sw - min(self.sw, self.sh * 4 // 3)) // 2, 0,
                   min(self.sw, self.sh * 4 // 3), self.sh)
        self.cx, self.cy, self.cw, self.ch = cfg.get("crop", default)       # 4:3 crop
        self.log = load_frames(os.path.join(logs_dir, f"aboda_v{cfg['clip']}_tracks.jsonl"))
        self.next_log = next(self.log, None)
        self.mon = LuggageMonitor(Config(aspect=self.sw / self.sh))
        self.frame, self.frame_idx = None, -1
        self.events = []                                             # (wall secs, event)

    def curate(self, frame: Frame) -> Frame:
        keep = []
        for b in frame.boxes:
            if b.label in BAGS:
                r = self.cfg["bags"]
                if r is None or not (r[0] <= b.cx <= r[2] and r[1] <= b.cy <= r[3]):
                    continue
            elif b.label not in PEOPLE:
                continue
            keep.append(b)
        frame.boxes = keep
        return frame

    def advance(self, t: float):
        """Run the logic and the video up to clip time t."""
        while self.next_log is not None and self.next_log[0] <= t:
            lt, f = self.next_log
            for e in self.mon.update(lt, self.curate(f)):
                if e["event"] not in EVENT_STYLE:
                    continue
                rel = lt - self.cfg["start"]
                # Debounce, as a control room would: "owner away" followed by "owner
                # back" within 3 s is detector flicker, not news. Drop both.
                if e["event"] == "owner_back":
                    prev = [x for x in self.events if x[1]["event"] == "owner_away"
                            and x[1]["bag_id"] == e["bag_id"] and rel - x[0] < 3.0]
                    if prev:
                        self.events.remove(prev[-1])
                        continue
                self.events.append((rel, e))
            self.next_log = next(self.log, None)
        want = int(round(t * self.src_fps))
        while self.frame_idx < want:
            ok, img = self.cap.read()
            if not ok:
                break
            self.frame, self.frame_idx = img, self.frame_idx + 1

    def remap(self, b: Box) -> Box:
        """Source-normalized box -> crop-normalized box."""
        x = (b.x * self.sw - self.cx) / self.cw
        y = (b.y * self.sh - self.cy) / self.ch
        return Box(b.label, b.confidence, x, y, b.w * self.sw / self.cw, b.h * self.sh / self.ch,
                   track_id=b.track_id)

    def scene(self):
        sc = self.mon.scene()
        return {"t": sc["t"],
                "people": [dict(p, box=self.remap(p["box"])) for p in sc["people"]],
                "bags": [dict(b, box=self.remap(b["box"])) for b in sc["bags"]],
                "links": [dict(l, owner_box=self.remap(l["owner_box"]),
                               bag_box=self.remap(l["bag_box"])) for l in sc["links"]]}

    def status(self, sc):
        bags = [b for b in sc["bags"] if b["state"] != "moving"]
        alerts = [b for b in bags if b["state"] == "alert"]
        away = [b for b in bags if b["state"] == "unattended"]
        if alerts:
            return "alert", max(b["secs"] for b in alerts), alerts[0]
        if away:
            return "unattended", max(b["secs"] for b in away), away[0]
        return "clear", 0.0, None

    def crop_image(self):
        return self.frame[self.cy:self.cy + self.ch, self.cx:self.cx + self.cw]


class Wall:
    def __init__(self, W, Hh, aboda_dir, logs_dir):
        self.W, self.H = W, Hh
        self.u = Hh / 1080
        self.tiles = [Tile(c, aboda_dir, logs_dir) for c in TILES]
        g = self.px(10)                                              # gutter
        self.g = g
        tw = (W - 4 * g) // 3
        th = tw * 3 // 4
        self.tw, self.th = tw, th
        self.rects = [(g + c * (tw + g), g + r * (th + g)) for r in range(2) for c in range(3)]
        self.grid_bottom = g + 2 * (th + g)
        self.huds = [H.Hud(tw, th, osd=False) for _ in self.tiles]
        fd = H.FONT_DIR
        self.bold = H._Text(os.path.join(fd, "Montserrat-Bold.ttf"))
        self.semi = H._Text(os.path.join(fd, "Montserrat-SemiBold.ttf"))
        self.last_alert = None          # (tile index, bag) of the newest alert
        self.clean = [None] * len(self.tiles)   # each tile without overlay, this frame

    def px(self, v):
        return max(1, int(round(v * self.u)))

    # ------------------------------------------------------------- drawing helpers
    def rect(self, img, x1, y1, x2, y2, rgb, t=-1):
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), bgr(rgb), t, cv2.LINE_8)

    def put(self, img, font, text, x, base, size, rgb):
        font.put(img, text, x, base, size, rgb)

    # ------------------------------------------------------------- one frame
    def render(self, k: int) -> np.ndarray:
        rel = k / FPS
        canvas = np.full((self.H, self.W, 3), bgr(BG), np.uint8)
        states = []
        for i, tile in enumerate(self.tiles):
            tile.advance(tile.cfg["start"] + rel)
            sc = tile.scene()
            st = tile.status(sc)
            states.append((st, sc))
            x, y = self.rects[i]
            img = cv2.resize(tile.crop_image(), (self.tw, self.th), interpolation=cv2.INTER_AREA)
            self.clean[i] = img
            img = H.blend(img, self.huds[i].render(sc))
            canvas[y:y + self.th, x:x + self.tw] = img
            self.tile_chrome(canvas, i, x, y, st, rel)
            if st[0] == "alert":
                newest = max((e for e in tile.events if e[1]["event"] == "alert"),
                             key=lambda e: e[0], default=None)
                if newest and (self.last_alert is None or newest[0] >= self.last_alert[2]):
                    self.last_alert = (i, st[2], newest[0])
        self.dashboard(canvas, states, rel)
        return canvas

    def tile_chrome(self, canvas, i, x, y, st, rel):
        tile = self.tiles[i]
        state = st[0]
        pulse = 0.5 + 0.5 * np.cos(rel * 2 * np.pi)
        if state == "alert":
            t = self.px(6)
            col = tuple(int(c * (0.45 + 0.55 * pulse)) for c in H.RED)
            self.rect(canvas, x - t // 2, y - t // 2, x + self.tw + t // 2, y + self.th + t // 2, col, t)
        elif state == "unattended":
            t = self.px(4)
            self.rect(canvas, x - t // 2, y - t // 2, x + self.tw + t // 2, y + self.th + t // 2, H.AMBER, t)
        # camera tag, top left inside the tile
        size, pad = max(13, self.px(20)), self.px(9)
        cap = self.bold.cap(size)
        w1 = self.bold.width(tile.cfg["cam"], size)
        w2 = self.semi.width(tile.cfg["name"], size)
        tw = pad + w1 + self.px(8) + w2 + pad
        th = cap + 2 * pad
        x0, y0 = x + self.px(10), y + self.px(10)
        self.rect(canvas, x0, y0, x0 + tw, y0 + th, H.PANEL)
        self.put(canvas, self.bold, tile.cfg["cam"], x0 + pad, y0 + pad + cap, size, H.TEXT)
        self.put(canvas, self.semi, tile.cfg["name"], x0 + pad + w1 + self.px(8), y0 + pad + cap,
                 size, H.GREY)

    # ------------------------------------------------------------- dashboard
    def dashboard(self, canvas, states, rel):
        g = self.g
        top = self.grid_bottom
        bottom = self.H - g
        cols = 3
        pw = (self.W - (cols + 1) * g) // cols
        panels = [(g + c * (pw + g), top, g + c * (pw + g) + pw, bottom) for c in range(cols)]
        self.cameras_panel(canvas, panels[0], states, rel)
        self.events_panel(canvas, panels[1], rel)
        self.alert_panel(canvas, panels[2], states, rel)

    def header(self, canvas, panel, title, right=None):
        x1, y1, x2, _ = panel
        size = max(13, self.px(22))
        cap = self.bold.cap(size)
        pad = self.px(18)
        self.put(canvas, self.bold, title, x1 + pad, y1 + pad + cap, size, H.TEXT)
        if right:
            w = self.semi.width(right, size)
            self.put(canvas, self.semi, right, x2 - pad - w, y1 + pad + cap, size, H.GREY)
        yl = y1 + 2 * pad + cap
        self.rect(canvas, x1 + pad, yl, x2 - pad, yl + max(1, self.px(1.5)), LINE)
        return yl + self.px(10)

    def cameras_panel(self, canvas, panel, states, rel):
        x1, y1, x2, y2 = panel
        self.rect(canvas, x1, y1, x2, y2, H.PANEL)
        y = self.header(canvas, panel, "Cameras", clock(rel))
        pad = self.px(18)
        n = len(self.tiles)
        row = (y2 - self.px(10) - y) / n
        size = max(13, self.px(22))
        cap = self.semi.cap(size)
        sq = self.px(12)
        rows = []
        for i, tile in enumerate(self.tiles):
            state, secs, _ = states[i][0]
            rows.append({"alert": (H.RED, f"Unattended {H._mss(secs)}"),
                         "unattended": (H.AMBER, f"Owner away {H._mss(secs)}"),
                         "clear": (H.GREEN, "All clear")}[state])
        # Room names only if every row still fits (the tiles carry them anyway).
        need = max(self.bold.width(t.cfg["cam"], size) + self.px(10) + self.semi.width(t.cfg["name"], size)
                   + self.px(16) + self.bold.width(r[1], size) for t, r in zip(self.tiles, rows))
        names = need <= (x2 - x1) - 2 * pad - sq - self.px(12)
        for i, tile in enumerate(self.tiles):
            state, secs, _ = states[i][0]
            ry = int(y + i * row)
            base = int(ry + row / 2 + cap / 2)
            col, text = rows[i]
            self.rect(canvas, x1 + pad, base - cap // 2 - sq // 2, x1 + pad + sq, base - cap // 2 + sq // 2,
                      col)
            xx = x1 + pad + sq + self.px(12)
            self.put(canvas, self.bold, tile.cfg["cam"], xx, base, size, H.TEXT)
            xx += self.bold.width(tile.cfg["cam"], size) + self.px(10)
            if names:
                self.put(canvas, self.semi, tile.cfg["name"], xx, base, size, H.GREY)
            tcol = col
            w = self.bold.width(text, size)
            self.put(canvas, self.bold, text, x2 - pad - w, base, size, tcol)

    def events_panel(self, canvas, panel, rel):
        x1, y1, x2, y2 = panel
        self.rect(canvas, x1, y1, x2, y2, H.PANEL)
        y = self.header(canvas, panel, "Events")
        pad = self.px(18)
        evs = sorted(((t, i, e) for i, tile in enumerate(self.tiles) for t, e in tile.events
                      if t <= rel), key=lambda x: -x[0])
        size = max(13, self.px(21))
        cap = self.semi.cap(size)
        row = cap + self.px(24)
        n = max(1, int((y2 - y - self.px(8)) // row))
        for j, (t, i, e) in enumerate(evs[:n]):
            text, col = EVENT_STYLE[e["event"]]
            base = int(y + j * row + row / 2 + cap / 2)
            self.rect(canvas, x1 + pad, base - cap - self.px(3), x1 + pad + self.px(5), base + self.px(3), col)
            xx = x1 + pad + self.px(16)
            self.put(canvas, self.semi, clock(t), xx, base, size, H.GREY)
            xx += self.semi.width("00:00:00", size) + self.px(14)
            cam = self.tiles[i].cfg["cam"]
            self.put(canvas, self.bold, cam, xx, base, size, H.TEXT)
            xx += self.bold.width(cam, size) + self.px(12)
            self.put(canvas, self.semi, text, xx, base, size, col)

    def alert_panel(self, canvas, panel, states, rel):
        x1, y1, x2, y2 = panel
        alerts = [i for i, s in enumerate(states) if s[0][0] == "alert"]
        pad = self.px(18)
        if not alerts or self.last_alert is None:
            self.rect(canvas, x1, y1, x2, y2, H.PANEL)
            y = self.header(canvas, panel, "Status")
            people = sum(len(s[1]["people"]) for s in states)
            bags = sum(len([b for b in s[1]["bags"] if b["state"] != "moving"]) for s in states)
            big = max(18, self.px(48))
            cap = self.bold.cap(big)
            any_away = any(s[0][0] == "unattended" for s in states)
            text, col = ("Owner away", H.AMBER) if any_away else ("All clear", H.GREEN)
            self.put(canvas, self.bold, text, x1 + pad, y + self.px(24) + cap, big, col)
            size = max(13, self.px(22))
            self.put(canvas, self.semi, f"{len(self.tiles)} cameras  ·  {people} people  ·  {bags} bags",
                     x1 + pad, y + self.px(24) + cap + self.px(40), size, H.GREY)
            return
        # red alert card: headline, camera, time away, live crop of the bag
        self.rect(canvas, x1, y1, x2, y2, H.RED_FILL)
        i, _, _ = self.last_alert
        tile = self.tiles[i]
        st, sc = states[i]
        secs = st[1]
        big = max(18, self.px(40))
        size = max(13, self.px(23))
        capb, caps = self.bold.cap(big), self.semi.cap(size)
        headline = "Unattended bag" if len(alerts) == 1 else f"{len(alerts)} unattended bags"
        self.put(canvas, self.bold, headline, x1 + pad, y1 + pad + capb, big, H.WHITE)
        yy = y1 + pad + capb + self.px(16) + caps
        self.put(canvas, self.semi, f"{tile.cfg['cam']}  {tile.cfg['name']}", x1 + pad, yy, size, H.WHITE)
        yy += caps + self.px(12)
        self.put(canvas, self.semi, f"Owner gone {H._mss(secs)}", x1 + pad, yy, size, H.WHITE)
        # crop around the bag from the tile as drawn on the canvas
        b = st[2]["box"]                 # crop around the bag, from the tile without overlay
        cxp, cyp = (b.x + b.w / 2) * self.tw, (b.y + b.h / 2) * self.th
        side = max(b.w * self.tw, b.h * self.th, self.px(60)) * 2.4
        sx1, sy1 = int(max(0, cxp - side * 0.6)), int(max(0, cyp - side / 2))
        sx2, sy2 = int(min(self.tw, sx1 + side * 1.2)), int(min(self.th, sy1 + side))
        crop = self.clean[i][sy1:sy2, sx1:sx2].copy()
        avail_h = y2 - (yy + self.px(18)) - pad
        avail_w = x2 - x1 - 2 * pad
        if crop.size and avail_h > 20:
            s = min(avail_h / crop.shape[0], avail_w / crop.shape[1])
            crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)),
                              interpolation=cv2.INTER_CUBIC)
            px1, py1 = x1 + pad, yy + self.px(18)
            canvas[py1:py1 + crop.shape[0], px1:px1 + crop.shape[1]] = crop
            self.rect(canvas, px1, py1, px1 + crop.shape[1], py1 + crop.shape[0], H.WHITE,
                      max(2, self.px(3)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", default="1440x1080")
    ap.add_argument("--out", default="wall.mp4")
    ap.add_argument("--preview", type=float, nargs="*", help="render stills at these times (s)")
    ap.add_argument("--aboda", default=os.path.expanduser("~/Datasets/ABODA-master"))
    ap.add_argument("--logs", default=os.path.join(ROOT, "results", "hero_tracks"))
    a = ap.parse_args()
    W, Hh = (int(v) for v in a.size.split("x"))
    wall = Wall(W, Hh, a.aboda, a.logs)
    n = int(DURATION * FPS)
    if a.preview is not None:
        want = sorted(int(round(t * FPS)) for t in a.preview)
        stem = os.path.splitext(a.out)[0]
        for k in range(n):
            img = wall.render(k)
            if want and k == want[0]:
                path = f"{stem}_{k / FPS:04.1f}s.png"
                cv2.imwrite(path, img)
                print(path)
                want.pop(0)
            if not want:
                break
        return
    out = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, Hh))
    for k in range(n):
        out.write(wall.render(k))
    out.release()
    print(a.out, f"{n} frames")


if __name__ == "__main__":
    main()
