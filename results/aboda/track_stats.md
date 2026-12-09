# Track IDs and confidences, from the recorded track logs

The README's two figures on track IDs and detector confidence ("The decision") come from
the board runs' track logs in this folder. Run from the repository root:

```bash
python3 - <<'PY'
import json, statistics as st
BAGS = {"handbag", "backpack", "suitcase"}

def frames(path):
    for line in open(path):
        r = json.loads(line)
        yield (r["pts"] if r["pts"] is not None else r["ts"]) / 1e9, r["boxes"]

# 1. Track IDs that were a person at one moment and a bag at another
for v in (1, 11):
    labels = {}
    for t, boxes in frames(f"results/aboda/aboda_v{v}_tracks.jsonl"):
        for tid, lab, conf, x, y, w, h in boxes:
            labels.setdefault(tid, set()).add(lab)
    both = [tid for tid, s in labels.items() if "person" in s and s & BAGS]
    print(f"video {v}: {len(both)} of {len(labels)} track IDs were both a person and a bag")

# 2. Video 1's backpack: in its owner's hand just before he sets it down (40 to 42 s),
#    and lying flat by the wall (after 55 s)
carried, flat = [], []
for t, boxes in frames("results/aboda/aboda_v1_tracks.jsonl"):
    for tid, lab, conf, x, y, w, h in boxes:
        cx, cy = x + w / 2, y + h / 2
        if lab not in BAGS:
            continue
        if 40 <= t < 42 and 0.19 <= cx <= 0.33:
            carried.append(conf)
        elif t >= 55 and 0.19 <= cx <= 0.31 and 0.62 <= cy <= 0.78:
            flat.append(conf)
for name, v in (("in hand", carried), ("lying flat", flat)):
    print(f"video 1 backpack {name}: {len(v)} detections, {min(v):.0f} to {max(v):.0f}%, median {st.median(v):.0f}%")
PY
```

Output, 2026-12-09:

```
video 1: 7 of 13 track IDs were both a person and a bag
video 11: 25 of 52 track IDs were both a person and a bag
video 1 backpack in hand: 34 detections, 15 to 65%, median 46%
video 1 backpack lying flat: 120 detections, 16 to 42%, median 37%
```

Video 1's backpack stands upright by the wall at 45 s and lies on its side from about 55 s
(checked by eye on the overlay frames). The window from 40 to 42 s is its owner holding it
just before setting it down.
