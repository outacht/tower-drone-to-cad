#!/usr/bin/env bash
# Install or update the app on an Ubuntu server, from the folder that holds streamlit_app/ and deploy/:
#   sudo bash deploy/install.sh
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
base=/opt/tower-inspection
settings=/etc/tower-inspection.env

id tower-inspection >/dev/null 2>&1 || useradd --system --no-create-home --shell /usr/sbin/nologin tower-inspection
mkdir -p "$base"
rm -rf "$base/app.new"
cp -r "$here/streamlit_app" "$base/app.new"
chown -R root:root "$base/app.new"
chmod -R a+rX "$base/app.new"

[ -x "$base/venv/bin/python" ] || python3 -m venv "$base/venv"
pip="$base/venv/bin/pip --disable-pip-version-check --no-cache-dir"
$pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
$pip install -q -r "$base/app.new/requirements-inference.txt"
# The standard OpenCV package needs a screen library that servers do not have.
$pip uninstall -q -y opencv-python opencv-python-headless
$pip install -q opencv-python-headless

if [ ! -f "$settings" ]; then
    (umask 077; printf 'TOWER_ADDRESS=127.0.0.1\nTOWER_PORT=8601\nTOWER_APP_PASSWORD=%s\n' "$(python3 -c 'import secrets; print(secrets.token_urlsafe(12))')" > "$settings")
fi

if [ ! -x "$base/cloudflared" ]; then
    curl -fsSL -o "$base/cloudflared" "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-$(dpkg --print-architecture)"
    chmod 755 "$base/cloudflared"
fi

rm -rf "$base/app"
mv "$base/app.new" "$base/app"
cp "$here"/deploy/*.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable -q tower-inspection tower-inspection-tunnel
systemctl restart tower-inspection
systemctl is-active -q tower-inspection-tunnel || systemctl start tower-inspection-tunnel
echo "Installed. The password is in $settings."
echo "The public address, new after each restart of the tunnel:"
sleep 8
journalctl -u tower-inspection-tunnel --no-pager -o cat | grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' | tail -1
