#!/usr/bin/env python3
"""Photos for the brand renders (brand v4), all from the app's own replay: the board's
recorded tracker output run through scripts/luggage.py, drawn with the studio brand's
overlay (fine.draw_luggage). Nothing here counts or times anything; every label is the app's.

    python3 scripts/brand_photos.py frames     # results/brand_frames/: clean frames and the app's scenes
    python3 scripts/brand_photos.py diagram    # images/src/assets/, the camera and desk blocks of both diagrams
    python3 scripts/brand_photos.py overlay    # images/overlay.png

frames steps the hero's six cameras (render_hero.Hero, the same curation, from T = 0) and keeps
the clean frame and the app's scene at the moments below. media/brand.json's covers call
thumb(), social() and hackster() through ~/Projects/studio/brand/tools/render.py: the corridor
2 s after its owner walked off, cropped round the bag and the owner, the bag's label as the
headline. Needs ~/Datasets/ABODA-master (restore it from the vault), numpy, Pillow, opencv,
fonttools and the studio brand (STUDIO, default ~/Projects/studio).
"""
import json
import os
import re
import sys

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
STUDIO = os.environ.get("STUDIO", os.path.expanduser("~/Projects/studio"))
sys.path.insert(0, os.path.join(STUDIO, "brand"))
import fine as F  # noqa: E402
import layouts as L  # noqa: E402
import tokens as TK  # noqa: E402

ABODA = os.environ.get("ABODA", os.path.expanduser("~/Datasets/ABODA-master"))
CACHE = os.path.join(ROOT, "results", "brand_frames")
FPS = 30
CORRIDOR = 4                         # render_hero.STAR
COVER_T = 10.5                       # the corridor 2 s after the owner walked off (the covers)
WALL_T = 20.0                        # all six cameras, three alerts on the desk (the diagram)
COVER_HEAD = 22                      # a cover's headline label before the cover's stroke scale (W / 850)
SCREEN_CAM = 2                       # the diagram's screen: CAM 02, clear, so red stays with the three alerts
OVERLAY_AT = (45.5, 59.5)            # images/overlay.png: ABODA video 1, the bag with its owner, then the alert
LETTERBOX = (60, 420)                # ABODA video 1 is 640 x 480 with black bars: its picture is rows 60 to 420


def box(b):
    return [round(b.x, 5), round(b.y, 5), round(b.w, 5), round(b.h, 5)]


def scene_json(sc):
    return {"people": [{"id": p["id"], "role": p["role"], "box": box(p["box"])} for p in sc["people"]],
            "bags": [{"id": b["id"], "state": b["state"], "secs": round(b["secs"], 3), "limit": b["limit"],
                      "owner": b["owner"], "box": box(b["box"])} for b in sc["bags"]],
            "links": [{"state": l["state"], "owner_box": box(l["owner_box"]), "bag_box": box(l["bag_box"])}
                      for l in sc["links"]]}


# ---------------------------------------------------------------- the app's moments
def frames():
    import cv2
    import render_hero as R
    hero = R.Hero(1440, 1080, ABODA, os.path.join(ROOT, "results", "hero_tracks"))
    want = {round(COVER_T * FPS): [CORRIDOR], round(WALL_T * FPS): list(range(6))}
    os.makedirs(CACHE, exist_ok=True)
    scenes = {}
    for k in range(max(want) + 1):
        T = k / FPS
        states = []
        for j, tile in enumerate(hero.tiles):     # every tile steps each frame, exactly as the hero does
            tile.advance(tile.cfg["start"] + T)
            sc = hero.tidy(j, tile.scene())
            states.append((tile.status(sc), sc))
        for i in want.get(k, []):
            tile = hero.tiles[i]
            (state, secs, _), sc = states[i]
            name = f"cam{i + 1}-{T:05.2f}"
            cv2.imwrite(os.path.join(CACHE, name + ".png"), tile.crop_image())
            scenes[name] = dict(scene_json(sc), cam=tile.cfg["cam"], name=tile.cfg["name"],
                                clip=f"video{tile.cfg['clip']}.avi", clip_t=round(tile.cfg["start"] + T, 3),
                                hero_t=T, status=state, status_secs=round(secs, 3))
            print(name, tile.cfg["cam"], tile.cfg["name"], state, round(secs, 2))
    json.dump(scenes, open(os.path.join(CACHE, "scenes.json"), "w"), indent=1)


def moment(i, T):
    key = f"cam{i + 1}-{T:05.2f}"
    sc = json.load(open(os.path.join(CACHE, "scenes.json")))[key]
    return Image.open(os.path.join(CACHE, key + ".png")).convert("RGB"), sc


# ---------------------------------------------------------------- cover photos (render.py)
def cover(W, H, badge=False):
    """photo_fn for a split cover W x H: the corridor frame, scaled up (Lanczos, a light
    unsharp mask), cropped round the bag and its owner, the bag's label as the headline.
    badge: keep YouTube's duration corner (fine.BADGE) free of the label."""
    def fn(w, h):
        frame, sc = moment(CORRIDOR, COVER_T)
        k = h / frame.height
        big = frame.resize((round(frame.width * k), h), Image.LANCZOS).filter(ImageFilter.UnsharpMask(1.6 * k, 60, 2))
        px = lambda b: (b[0] * big.width, b[1] * big.height, b[2] * big.width, b[3] * big.height)    # noqa: E731
        win = F.best_window(big.size, w / h, must=[px(b["box"]) for b in sc["bags"]],
                            want=[px(p["box"]) for p in sc["people"]], pad=round(0.05 * w))
        clear = None
        if badge:
            bw, bh = F.BADGE[0] * W, F.BADGE[1] * H
            clear = (win[2] - bw, win[3] - bh, bw, bh)
        return F.draw_luggage(big, sc, s=W / 850, headline=COVER_HEAD, window=win, clear=clear)
    return fn


thumb = cover(1280, 720, badge=True)
social = cover(1280, 640)
hackster = cover(1600, 1200)


# ---------------------------------------------------------------- the diagram
def diagram():
    """images/src/assets for images/src/how-it-works.html and its phone variant: the hero's six
    cameras at T = 20.0 s, clean (they are the input); a 4:3 cut round each bag the app has
    raised an alert for, with its thin alert box; the screen, a camera the app has as clear,
    with its overlay. Both HTML files get their camera block (a camera whose alert reached the
    desk framed in red, one with a running timer in amber) and their desk block (one solid red
    card per alert, newest first, with the app's timer) from the app's scenes."""
    a = os.path.join(ROOT, "images", "src", "assets")
    os.makedirs(a, exist_ok=True)
    alerts, status = [], []
    for i in range(6):
        im, sc = moment(i, WALL_T)
        im.resize((248, 186), Image.LANCZOS).save(f"{a}/cam{i + 1}.jpg", quality=92)
        status.append(sc["status"])
        if sc["status"] == "alert":
            alerts.append((sc["status_secs"], i, sc))
    frame = {"alert": "photo alert", "unattended": "photo warn"}
    cams = {"full": [f'  <img class="{frame.get(st, "photo")}" id="cam{i + 1}" src="assets/cam{i + 1}.jpg" alt="" '
                     f'style="left:80px; top:{308 + 134 * i}px; width:152px; height:114px">' for i, st in enumerate(status)],
            "phone": [f'  <img class="{frame.get(st, "photo")}" src="assets/cam{i + 1}.jpg" alt="" '
                      f'style="left:{80 + 156 * i}px; top:284px; width:140px; height:105px">' for i, st in enumerate(status)]}
    rows = {"full": [], "phone": []}
    for k, (secs, i, sc) in enumerate(sorted(alerts)):     # newest alert first: the shortest wait past the limit
        im, _ = moment(i, WALL_T)
        im = F.draw_luggage(im.resize((960, 720), Image.LANCZOS), sc, s=1.0, chips=False)
        x, y, w, h = (v * k_ for v, k_ in zip(sc["bags"][0]["box"], (960, 720, 960, 720)))
        rw = min(960, max(w * 2.6, h * 2.6 * 4 / 3, 240))
        rh = rw * 3 / 4
        x1 = min(max(0, x + w / 2 - rw / 2), 960 - rw)
        y1 = min(max(0, y + h / 2 - rh / 2), 720 - rh)
        name = f"alert-cam{i + 1:02d}.jpg"
        im.crop((round(x1), round(y1), round(x1 + rw), round(y1 + rh))).resize((240, 180), Image.LANCZOS).save(
            f"{a}/{name}", quality=92)
        img, t, where = f'<img src="assets/{name}" alt="">', f'<div class="t">{F.mss(secs)}</div>', \
            f'<div class="name">Unattended</div><div class="what">{sc["cam"]} {sc["name"]}</div>'
        rows["full"].append(f'  <div class="card alert desk" id="a{k + 1}" style="left:1112px; top:{308 + 116 * k}px; '
                            f'width:408px">{img}{where}{t}</div>')
        rows["phone"].append(f'  <div class="card alert desk" id="a{k + 1}" style="left:612px; top:{528 + 142 * k}px; '
                             f'width:388px">{img}{t}{where}</div>')
        print(name, sc["cam"], sc["name"], "alert", F.mss(secs))
    assert len(alerts) == 3, "the desk holds three cards"
    im, sc = moment(SCREEN_CAM - 1, WALL_T)
    assert sc["status"] == "clear", sc["status"]
    F.draw_luggage(im.resize((384, 288), Image.LANCZOS), sc, s=1.6, chips=False).save(f"{a}/screen.jpg", quality=92)
    for kind, fn in (("full", "how-it-works.html"), ("phone", "how-it-works-phone.html")):
        path = os.path.join(ROOT, "images", "src", fn)
        html = open(path).read()
        for block, lines in (("cams", cams[kind]), ("alerts", rows[kind])):
            text = f"<!-- {block}: written by brand_photos.py diagram -->\n" + "\n".join(lines) + f"\n  <!-- /{block} -->"
            html, n = re.subn(rf"<!-- {block}: written by brand_photos.py diagram -->.*?<!-- /{block} -->",
                              lambda m: text.lstrip(), html, flags=re.S)
            assert n == 1, f"{fn}: no {block} block"
        if kind == "full":
            assert f'{sc["cam"]} {sc["name"]}' in html, "the screen's camera"
        open(path, "w").write(html)


# ---------------------------------------------------------------- the overlay still
def overlay():
    """images/overlay.png: ABODA video 1 replayed through the app from its start (the
    board's track log, results/aboda/aboda_v1_tracks.jsonl), two moments side by side: the
    bag with its owner, then the alert. The strip under them names the clip."""
    import cv2
    from luggage import Config, LuggageMonitor
    from render_hero import Hero
    from replay import load_frames
    cap = cv2.VideoCapture(os.path.join(ABODA, "video1.avi"))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    mon = LuggageMonitor(Config(aspect=W / H))
    want, panels = list(OVERLAY_AT), []
    for t, fr in load_frames(os.path.join(ROOT, "results", "aboda", "aboda_v1_tracks.jsonl")):
        mon.update(t, fr)
        if want and t >= want[0]:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, img = cap.read()
            assert ok
            sc = Hero.norm(mon.scene())
            states = [(b["state"], F.mss(b["secs"])) for b in sc["bags"] if b["state"] != "moving"]
            print(f"overlay: {t:.2f} s", states, len(sc["people"]), "people")
            big = Image.fromarray(img[:, :, ::-1]).resize((960, 720), Image.LANCZOS).filter(
                ImageFilter.UnsharpMask(2.4, 60, 2))
            win = (0, round(LETTERBOX[0] * 720 / H), 960, round(LETTERBOX[1] * 720 / H))    # the picture, without its black bars
            panels.append(F.draw_luggage(big, sc, s=0.8, window=win, tag=f"CAM 01  {F.mss(t)}"))
            want.pop(0)
        if not want:
            break
    g = 16
    ph = panels[0].height
    both = Image.new("RGB", (2 * 960 + g, ph), TK.INK)
    for k, p in enumerate(panels):
        both.paste(p, (k * (960 + g), 0))
    img = L.with_strip(both, "Corridor", "ABODA video 1: the bag with its owner, then the alert to the desk")
    img.save(os.path.join(ROOT, "images", "overlay.png"), optimize=True)
    print("images/overlay.png", img.size)


if __name__ == "__main__":
    {"frames": frames, "diagram": diagram, "overlay": overlay}[sys.argv[1]]()
