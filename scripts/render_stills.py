#!/usr/bin/env python3
"""Render overlay stills: replay a track log through the logic, draw the HUD on the
matching video frames, save PNGs. Runs anywhere OpenCV (with freetype) can read the video.

    python3 render_stills.py --video clip.mp4 --log clip_tracks.jsonl --at 45.5 52 59.5 --out stills/
"""
import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hud import Hud, blend, clock_text  # noqa: E402
from luggage import Config, LuggageMonitor  # noqa: E402
from replay import load_frames  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--at", type=float, nargs="+", required=True, help="times in seconds")
    ap.add_argument("--out", default="stills")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    mon = LuggageMonitor(Config(aspect=W / H))
    hud = Hud(W, H)
    os.makedirs(a.out, exist_ok=True)
    want = sorted(a.at)
    name = os.path.splitext(os.path.basename(a.video))[0]
    for t, frame in load_frames(a.log):
        mon.update(t, frame)
        while want and t >= want[0]:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, img = cap.read()
            if ok:
                out = blend(img, hud.render(mon.scene(), clock=clock_text(t)))
                path = os.path.join(a.out, f"{name}_{want[0]:06.1f}s.png")
                cv2.imwrite(path, out)
                print(path)
            want.pop(0)
        if not want:
            break


if __name__ == "__main__":
    main()
