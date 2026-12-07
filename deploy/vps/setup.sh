#!/usr/bin/env bash
# One-time setup of a fresh Ubuntu 24.04 VM (Oracle Cloud Always Free, Ampere A1)
# to serve halleywiki.com. Run from a checkout of this repo, as root:
#   sudo bash deploy/vps/setup.sh <git-repo-url>
set -euo pipefail

REPO_URL="${1:?usage: setup.sh <git-repo-url>}"
APP_USER=halley
BASE=/srv/halleywiki
SRC="$(cd "$(dirname "$0")" && pwd)"

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y git curl ca-certificates build-essential sqlite3 gnupg \
  debian-keyring debian-archive-keyring apt-transport-https netfilter-persistent iptables-persistent

# Node 22 (matches local dev).
if ! command -v node >/dev/null || ! node -v | grep -q '^v22'; then
  curl -fsSL https://deb.nodesource.com/setup_22.x | bash -
  apt-get install -y nodejs
fi

# Caddy: reverse proxy + TLS with the Cloudflare origin certificate.
if ! command -v caddy >/dev/null; then
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' > /etc/apt/sources.list.d/caddy-stable.list
  apt-get update && apt-get install -y caddy
fi

# Swap: `next build` peaks above what a small shape (1 OCPU / 6 GB) has.
if ! swapon --show | grep -q /swapfile; then
  fallocate -l 8G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

# Oracle's Ubuntu images ship iptables rules that drop everything but SSH.
# (The VCN security list must also allow 80/443, see README.md.)
for port in 80 443; do
  iptables -C INPUT -p tcp --dport "$port" -m state --state NEW -j ACCEPT 2>/dev/null ||
    iptables -I INPUT 5 -p tcp --dport "$port" -m state --state NEW -j ACCEPT
done
netfilter-persistent save

# Layout:
#   repo/            clone the releases are checked out from (git worktrees)
#   releases/<sha>/  one built checkout per deploy (newest 3 kept)
#   current -> releases/<sha>
#   shared/env       secrets + config, sourced at build and at runtime
#   shared/data/     SQLite database (survives deploys)
id "$APP_USER" >/dev/null 2>&1 || useradd -m -s /bin/bash "$APP_USER"
mkdir -p "$BASE"/{releases,shared/data}
[ -d "$BASE/repo/.git" ] || git clone "$REPO_URL" "$BASE/repo"
[ -f "$BASE/shared/env" ] || install -m 600 "$SRC/env.example" "$BASE/shared/env"
install -m 755 "$SRC/deploy.sh" "$BASE/deploy.sh"
install -m 755 "$SRC/run.sh" "$BASE/shared/run.sh"
chown -R "$APP_USER:$APP_USER" "$BASE"

install -m 644 "$SRC/halleywiki.service" /etc/systemd/system/halleywiki.service
systemctl daemon-reload
systemctl enable halleywiki
install -m 644 "$SRC/Caddyfile" /etc/caddy/Caddyfile

# The app user may restart the app and nothing else.
echo "$APP_USER ALL=(root) NOPASSWD: /usr/bin/systemctl restart halleywiki" > /etc/sudoers.d/halleywiki
chmod 440 /etc/sudoers.d/halleywiki

echo "Setup done. Next steps: README.md, sections 4-6."
