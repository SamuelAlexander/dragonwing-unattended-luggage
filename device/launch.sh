#!/usr/bin/env bash
# What the desktop icon runs: the live camera demo, full screen on the board's monitor.
#
# A double-clicked icon has no terminal, so output goes to a log and a dialog appears
# if the app fails. Starts the QIM SDK container when it isn't running, or when the
# webcam it was given has changed (cameras are passed in at container start).
set -uo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
NAME=qimsdk21
APP=/home/qimsdk/luggage/scripts/luggage_app.py

LOG_DIR="$HOME/.cache/unattended-luggage"
LOG="$LOG_DIR/last-run.log"
mkdir -p "$LOG_DIR"
: >"$LOG"

# One instance at a time: a second copy would fight the first for the camera.
exec 9>"$LOG_DIR/lock"
if ! flock -n 9; then
    notify-send "Unattended Luggage" "Already running." 2>/dev/null
    exit 0
fi

uvc_nodes() {   # capture nodes of USB webcams, as start_container.sh passes them
    for d in /sys/class/video4linux/video*; do
        case "$(cat "$d/name" 2>/dev/null)" in cam-req-mgr|cam_sync|"") continue ;; esac
        case "$(basename "$d")" in video32|video33) continue ;; esac
        echo "/dev/$(basename "$d")"
    done
}
# Docker without a password prompt (an icon has no terminal): through the docker
# group (README Step 1), else through passwordless sudo.
DOCKER=(docker)
docker info >/dev/null 2>&1 || DOCKER=(sudo -n docker)
need_start=0
if ! "${DOCKER[@]}" ps --format '{{.Names}}' | grep -qx "$NAME"; then
    need_start=1
else
    for n in $(uvc_nodes); do
        "${DOCKER[@]}" exec "$NAME" test -e "$n" || need_start=1
    done
    # keyboards (for the app's keys) arrived in a later version of start_container.sh
    "${DOCKER[@]}" exec "$NAME" test -d /dev/input || need_start=1
fi
if [ -z "$(uvc_nodes)" ]; then
    zenity --error --title="Unattended Luggage" --width=420 \
        --text="No USB webcam found. Plug one in and launch again." 2>/dev/null
    exit 1
fi
if [ "$need_start" = 1 ]; then
    "$ROOT/scripts/start_container.sh" "$ROOT" >>"$LOG" 2>&1 || true
fi

echo "== $(date) 1920x1080" >>"$LOG"
"${DOCKER[@]}" exec "$NAME" python3 "$APP" --input camera --display \
    --width 1920 --height 1080 --events /home/qimsdk/luggage/results/live >>"$LOG" 2>&1
status=$?

# 129/130/143 are HUP/INT/TERM: logout, Ctrl+C or kill. Stopped, not crashed.
case "$status" in 0|129|130|143) exit 0 ;; esac
exec 9>&-
detail="$(grep -E 'Error|error|Traceback|No USB' "$LOG" | grep -v -E 'qmmf|vadisplay|v4l2object' \
          | tail -n 6 | tr -d '<>&')"
zenity --error --title="Unattended Luggage" --width=520 \
    --text="Unattended Luggage stopped unexpectedly (exit $status).\n\n$detail\n\nFull log: $LOG" \
    2>/dev/null
exit "$status"
