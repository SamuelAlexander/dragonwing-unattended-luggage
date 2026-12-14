#!/usr/bin/env python3
"""The measured numbers the media show, read from the raw results into one JSON file.

    python3 scripts/media_numbers.py            # writes results/media_numbers.json

render_video.py (the numbers cards) and media/brand.json (render.py's "@results/media_numbers.json#..."
references) read this file, so no number on a card or cover is typed by hand. Each value comes
from the file results/claims.tsv cites for it:

  npu_ms        results/bench/npu_pipeline.txt       run 1's p50, qtimltflite per frame (claim npu)
  cpu8_ms       results/bench/cpu_xnnpack.jsonl      mean_ms at 8 threads (claims cpu8, cpu_threads)
  e2e_fps       results/bench/six_streams/one_1080p/run_1.log   end-to-end FPS, one stream (claim e2e)
  six_fps       results/bench/six_streams/six_1080p/run_3.log   end-to-end FPS, six streams (claim six)
  caught, timed results/aboda/eval.json              abandonments_detected (claims caught, timed)
  clips         results/aboda/aboda_v*/              the ABODA clips run on the board (claim clips)
  false_alerts  results/aboda/eval.json + events     false alerts in the timed clips, plus every alert
                                                     in the clips without a left bag
  alert_s       results/aboda/eval.json              the alert threshold the evaluation ran with
"""
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")


def fps(path):
    return float(re.search(r"end-to-end=([\d.]+) FPS", open(path).read()).group(1))


def main():
    npu = float(re.search(r"^1 n \d+ mean [\d.]+ p50 ([\d.]+)", open(f"{R}/bench/npu_pipeline.txt").read(), re.M).group(1))
    cpu = {r["threads"]: r for r in map(json.loads, open(f"{R}/bench/cpu_xnnpack.jsonl"))}
    ev = json.load(open(f"{R}/aboda/eval.json"))
    caught, timed = (int(v) for v in ev["summary"]["abandonments_detected"].split("/"))
    clips = sorted(d for d in glob.glob(f"{R}/aboda/aboda_v*/") if os.path.isdir(d))
    in_eval = {t["take"] for t in ev["takes"]}
    false = ev["summary"]["false_alerts_total"]
    for d in clips:                         # a clip with no left bag: every alert in it is false
        if os.path.basename(d.rstrip("/")) not in in_eval:
            false += sum(json.loads(line)["event"] == "alert" for line in open(f"{d}events/events.jsonl"))
    out = {"npu_ms": npu, "cpu8_ms": cpu[8]["mean_ms"], "cpu_threads": cpu[8]["threads"],
           "e2e_fps": fps(f"{R}/bench/six_streams/one_1080p/run_1.log"),
           "six_fps": fps(f"{R}/bench/six_streams/six_1080p/run_3.log"),
           "caught": caught, "timed": timed, "clips": len(clips), "false_alerts": false,
           "alert_s": ev["summary"]["settings"]["alert_after_s"]}
    path = f"{R}/media_numbers.json"
    json.dump(out, open(path, "w"), indent=1)
    open(path, "a").write("\n")
    print(path, out)


if __name__ == "__main__":
    main()
