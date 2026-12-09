#!/bin/bash
# Run the luggage app over every video in a folder (inside the qimsdk21 container).
#
#   scripts/run_batch.sh test-data/aboda results/aboda [extra luggage_app.py flags]
#
# Per video <name>: <out>/<name>/overlay.mp4, <out>/<name>/events/ (events.jsonl, alert
# JSONs and snapshots) and <out>/<name>_tracks.jsonl (raw tracks, for replay/evaluate).
set -uo pipefail
IN=${1:?input folder}
OUT=${2:?output folder}
shift 2
cd "$(dirname "$0")/.."
mkdir -p "$OUT"
for f in "$IN"/*.mp4 "$IN"/*.mov "$IN"/*.MOV; do
  [ -e "$f" ] || continue
  name=$(basename "${f%.*}")
  mkdir -p "$OUT/$name"
  python3 scripts/luggage_app.py --input "$f" --output "$OUT/$name/overlay.mp4" \
    --events "$OUT/$name/events" --log "$OUT/${name}_tracks.jsonl" "$@" \
    > "$OUT/$name/run.log" 2>&1
  echo "$name: $(grep -E '^frames=' "$OUT/$name/run.log") alerts=$(grep -c '"event": "alert"' "$OUT/$name/events/events.jsonl" 2>/dev/null)"
done
