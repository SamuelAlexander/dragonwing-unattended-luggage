#!/bin/bash
# Six copies of the app at once, flat out, each with its own MP4 output: can one board
# keep up with six cameras? Run inside the qimsdk21 container.
#
#   scripts/six_streams.sh <video> <out folder> [extra luggage_app.py flags]
#
# Prints each stream's summary line (frames, wall time, FPS). If every stream stays above
# a camera's frame rate while all six run, the board has room for six such cameras.
set -u
IN=${1:?input video}
OUT=${2:?output folder}
shift 2
cd "$(dirname "$0")/.."
mkdir -p "$OUT"
start=$(date +%s.%N)
for i in 1 2 3 4 5 6; do
  python3 scripts/luggage_app.py --input "$IN" --output "/tmp/six_$i.mp4" --events "" \
    --camera-name "CAM 0$i" "$@" > "$OUT/run_$i.log" 2>&1 &
done
wait
end=$(date +%s.%N)
for i in 1 2 3 4 5 6; do
  echo "stream $i: $(grep -E '^frames=' "$OUT/run_$i.log")"
done
python3 -c "import sys; print(f'all six done in {float(sys.argv[2]) - float(sys.argv[1]):.1f} s')" "$start" "$end"
