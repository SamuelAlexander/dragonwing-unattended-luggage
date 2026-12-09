#!/usr/bin/env python3
"""Score the luggage logic against hand-labelled event times.

Inputs: a labels CSV (one row per take, times as m:ss.s or seconds)

    take,set_down,owner_leaves,owner_back,picked_up,picked_up_by[,aspect]
    A1,0:07.5,0:13.0,,,
    C1,0:06.0,0:11.2,,0:38.4,P2

(optional `aspect` = frame width/height, when takes differ from --aspect)

and a folder holding each take's raw track log as <take>_tracks.jsonl (luggage_app.py
--log). The logic is replayed per take, so settings can be swept without the board.

Per take it reports whether an alert was expected, when the first alert fired, the
latency beyond the configured wait (alert time - owner_leaves - alert_after), alerts
that should not have happened, and who the pick-up was attributed to.

    python3 evaluate.py test-data/staged/labels.csv results/staged --out results/eval.md
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import config_args, config_from, load_frames, replay  # noqa: E402

TOL_EARLY_S = 1.0        # an alert this much before the labelled time still counts


def secs(v: str) -> float | None:
    v = (v or "").strip()
    if not v:
        return None
    if ":" in v:
        m, s = v.split(":")
        return int(m) * 60 + float(s)
    return float(v)


def duration(log: str) -> float:
    ts = [t for t, _ in load_frames(log)]
    return ts[-1] - ts[0] if len(ts) > 1 else 0.0


def score_take(row: dict, events: list[dict], alert_after: float) -> dict:
    leaves, back = secs(row.get("owner_leaves")), secs(row.get("owner_back"))
    picked, by = secs(row.get("picked_up")), (row.get("picked_up_by") or "").strip()
    # The owner is gone for this long before the bag is attended again.
    end = min([x for x in (back, picked) if x is not None], default=None)
    expected = leaves is not None and (end is None or end - leaves > alert_after)
    alerts = [e for e in events if e["event"] == "alert"]
    res = {"take": row["take"], "alert_expected": expected, "alerts": len(alerts)}

    good = [e for e in alerts if leaves is not None and e["t"] >= leaves - TOL_EARLY_S
            and (end is None or e["t"] <= end + 1.0)] if expected else []
    res["false_alerts"] = len(alerts) - (1 if good else 0)
    if expected:
        res["detected"] = bool(good)
        if good:
            res["alert_t"] = round(good[0]["t"], 2)
            res["latency_s"] = round(good[0]["t"] - leaves - alert_after, 2)
    if back is not None and expected:
        res["cleared_on_return"] = any(e["event"] in ("cleared", "picked_up_by_owner")
                                       and e["t"] >= back - 1.0 for e in events)
    if picked is not None:
        pick = [e for e in events if e["event"] in ("picked_up_by_owner", "removed_by_other")
                and abs(e["t"] - picked) < 5.0]
        got = ("P1" if pick and pick[0]["event"] == "picked_up_by_owner"
               else "P2" if pick else "missed")
        res["pickup"] = f"{got} (labelled {by or '?'})"
        res["pickup_ok"] = got == (by or got)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels")
    ap.add_argument("logs", help="folder with <take>_tracks.jsonl")
    ap.add_argument("--out", help="write a Markdown report here (and .json beside it)")
    config_args(ap)
    a = ap.parse_args()
    cfg = config_from(a)

    rows = list(csv.DictReader(open(a.labels), skipinitialspace=True))
    results, clean_minutes, clean_false = [], 0.0, 0
    for row in rows:
        log = os.path.join(a.logs, f"{row['take'].strip()}_tracks.jsonl")
        if not os.path.exists(log):
            print(f"skip {row['take']}: no {log}")
            continue
        row = {k.strip(): v for k, v in row.items()}
        take_cfg = cfg
        if (row.get("aspect") or "").strip():     # optional column: frame width/height
            take_cfg = dataclasses.replace(cfg, aspect=float(row["aspect"]))
        r = score_take(row, replay(log, take_cfg), cfg.alert_after_s)
        if not r["alert_expected"]:
            clean_minutes += duration(log) / 60
            clean_false += r["false_alerts"]
        results.append(r)

    exp = [r for r in results if r["alert_expected"]]
    lat = sorted(r["latency_s"] for r in exp if "latency_s" in r)
    summary = {
        "settings": {"alert_after_s": cfg.alert_after_s, "away_factor": cfg.away_factor,
                     "adopt_after_s": cfg.adopt_after_s, "static_s": cfg.static_s},
        "abandonments_detected": f"{sum(r.get('detected', False) for r in exp)}/{len(exp)}",
        "latency_beyond_wait_s": {"median": lat[len(lat) // 2], "max": lat[-1]} if lat else None,
        "false_alerts_total": sum(r["false_alerts"] for r in results),
        "false_alerts_per_min_on_no_alert_takes":
            round(clean_false / clean_minutes, 3) if clean_minutes else None,
        "no_alert_minutes": round(clean_minutes, 2),
    }

    cols = ["take", "alert_expected", "detected", "alert_t", "latency_s", "alerts",
            "false_alerts", "cleared_on_return", "pickup"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in results:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    report = "\n".join(lines) + "\n\n```json\n" + json.dumps(summary, indent=2) + "\n```\n"
    print(report)
    if a.out:
        with open(a.out, "w") as f:
            f.write(report)
        with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
            json.dump({"summary": summary, "takes": results}, f, indent=2)


if __name__ == "__main__":
    main()
