#!/usr/bin/env python3
"""Re-run the luggage logic offline on a raw track log (luggage_app.py --log).

The board's pipeline stays the source of truth for detections and tracks; this lets
you try alert settings on any machine in a second, without re-running the video.

    python3 replay.py results/A1_tracks.jsonl --alert-after 10 --away-factor 2
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from imsdk_meta import Box, Frame  # noqa: E402
from luggage import Config, LuggageMonitor  # noqa: E402


def load_frames(path: str):
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            boxes = [Box(lab, conf, x, y, w, h, track_id=tid)
                     for tid, lab, conf, x, y, w, h in r["boxes"]]
            yield (r["pts"] if r["pts"] is not None else r["ts"]) / 1e9, Frame(r["ts"], boxes)


def replay(path: str, cfg: Config) -> list[dict]:
    m = LuggageMonitor(cfg)
    events = []
    for i, (t, frame) in enumerate(load_frames(path), 1):
        for e in m.update(t, frame):
            e["frame"] = i
            events.append(e)
    return events


def config_args(ap: argparse.ArgumentParser) -> None:
    d = Config()
    ap.add_argument("--alert-after", type=float, default=d.alert_after_s)
    ap.add_argument("--away-factor", type=float, default=d.away_factor)
    ap.add_argument("--adopt-after", type=float, default=d.adopt_after_s)
    ap.add_argument("--static", type=float, default=d.static_s)
    ap.add_argument("--aspect", type=float, default=d.aspect,
                    help="frame width/height (16/9 for 1080p landscape)")


def config_from(a) -> Config:
    d = Config()
    return Config(alert_after_s=a.alert_after, away_factor=a.away_factor,
                  back_factor=min(d.back_factor, a.away_factor * 0.75),
                  adopt_after_s=a.adopt_after, static_s=a.static, aspect=a.aspect)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    config_args(ap)
    a = ap.parse_args()
    for e in replay(a.log, config_from(a)):
        print(json.dumps(e))


if __name__ == "__main__":
    main()
