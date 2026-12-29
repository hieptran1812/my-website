#!/usr/bin/env bash
# systemd entry point: starts whatever release `current` points at.
set -euo pipefail
BASE=/srv/halleywiki
set -a; . "$BASE/shared/env"; set +a
cd "$(readlink -f "$BASE/current")"
# Node's default heap (about 2 GB on this 6 GB VM) crashed the server with
# "heap out of memory" 13 times in December 2026.
export NODE_OPTIONS="--max-old-space-size=3584"
export DEPLOY_SHA="$(basename "$PWD")" NODE_ENV=production NEXT_TELEMETRY_DISABLED=1
exec node node_modules/next/dist/bin/next start -H 127.0.0.1 -p 3000
