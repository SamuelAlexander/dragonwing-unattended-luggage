#!/usr/bin/env bash
# Put an Unattended Luggage icon on the board's desktop and in the app grid.
# Assumes the QIM SDK container image is pulled and the sample models downloaded
# (see the README). Safe to run again.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
ROOT="$(pwd)"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
chmod +x device/launch.sh scripts/start_container.sh

entry="$(mktemp)"
sed "s|@ROOT@|$ROOT|g" device/unattended-luggage.desktop > "$entry"
mkdir -p "$HOME/.local/share/applications"
install -m 644 "$entry" "$HOME/.local/share/applications/unattended-luggage.desktop"
desktop_dir="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
mkdir -p "$desktop_dir"
install -m 755 "$entry" "$desktop_dir/unattended-luggage.desktop"
rm -f "$entry"

# GNOME only launches desktop files marked trusted (right-click > Allow Launching).
if ! gio set "$desktop_dir/unattended-luggage.desktop" metadata::trusted true 2>/dev/null; then
    echo "Could not mark the icon trusted: right-click it and choose Allow Launching."
fi
echo "Done. Double-click Unattended Luggage on the desktop, or run: $ROOT/device/launch.sh"
