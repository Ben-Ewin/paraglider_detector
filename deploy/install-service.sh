#!/usr/bin/env bash
# Install (or update) the monitor as a systemd service that starts at boot and restarts if it crashes.
# Run from anywhere as your normal user (it uses sudo where needed):
#     bash deploy/install-service.sh
# Safe to run again, e.g. after moving the folder; an existing password file is left alone.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_AS="${SUDO_USER:-$USER}"
UNIT=/etc/systemd/system/paraglider-detector.service
ENV_FILE=/etc/paraglider-detector.env

[ -x "$DIR/.venv/bin/python" ] || { echo "no $DIR/.venv - do the Setup steps in README.md first"; exit 1; }
[ -f "$DIR/models/best.pt" ] || echo "warning: $DIR/models/best.pt is missing (the monitor will fail to start)"

if ! sudo test -f "$ENV_FILE"; then
    read -rsp "SMTP (Gmail app) password - input hidden, spaces are removed: " PW; echo
    sudo install -m 600 -o root -g root /dev/null "$ENV_FILE"
    printf 'PARAGLIDER_SMTP_PASSWORD=%s\n' "${PW// /}" | sudo tee "$ENV_FILE" >/dev/null
    unset PW
    echo "password saved to $ENV_FILE (readable by root only)"
fi

sed -e "s|@DIR@|$DIR|g" -e "s|@USER@|$RUN_AS|g" "$DIR/deploy/paraglider-detector.service" \
    | sudo tee "$UNIT" >/dev/null
# make time-sync.target actually wait for the clock to be set at boot (harmless if already enabled)
sudo systemctl enable systemd-time-wait-sync.service 2>/dev/null || true
sudo systemctl daemon-reload
sudo systemctl enable paraglider-detector
sudo systemctl restart paraglider-detector
echo "installed: $UNIT (runs as $RUN_AS from $DIR)"
echo "follow the log with:  journalctl -u paraglider-detector -f"
