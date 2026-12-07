#!/usr/bin/env bash
# Build one commit into its own release dir, point `current` at it, restart,
# health-check, roll back if the new release does not answer.
# Usage (as the app user):  /srv/halleywiki/deploy.sh <commit-sha>
set -euo pipefail

SHA="${1:?usage: deploy.sh <commit-sha>}"
BASE=/srv/halleywiki
KEEP=3

exec 9>"$BASE/deploy.lock"
flock 9  # one deploy at a time

git -C "$BASE/repo" fetch --quiet origin
SHA="$(git -C "$BASE/repo" rev-parse --verify "$SHA^{commit}")"
REL="$BASE/releases/$SHA"

set -a; . "$BASE/shared/env"; set +a
# scripts/generatedR2.ts fetch waits for the CI-built indexes of this exact
# commit (it reads VERCEL_GIT_COMMIT_SHA); DEPLOY_SHA keys the R2 fetch cache
# in src/lib/contentSource.ts.
export VERCEL_GIT_COMMIT_SHA="$SHA" DEPLOY_SHA="$SHA"
# Build heap: ~70% of RAM (12 GB on the 24 GB A1 shape, ~4 GB on 6 GB).
MEM_MB=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)
export NODE_OPTIONS="--max-old-space-size=$(( MEM_MB * 7 / 10 ))" NEXT_TELEMETRY_DISABLED=1

PREV="$(readlink -f "$BASE/current" 2>/dev/null || true)"

if [ ! -f "$REL/.next/BUILD_ID" ]; then
  git -C "$BASE/repo" worktree remove --force "$REL" 2>/dev/null || rm -rf "$REL"
  git -C "$BASE/repo" worktree prune
  git -C "$BASE/repo" worktree add --detach "$REL" "$SHA"
  cd "$REL"

  # Reuse node_modules (hardlinks) when the lockfile did not change.
  if [ -n "$PREV" ] && [ -d "$PREV/node_modules" ] && cmp -s "$PREV/package-lock.json" package-lock.json; then
    cp -al "$PREV/node_modules" node_modules
    npx prisma generate
  else
    npm ci --no-audit --no-fund
  fi

  npx prisma migrate deploy
  npm run fetch-generated
  npx next build
fi

ln -sfn "$REL" "$BASE/current"
sudo /usr/bin/systemctl restart halleywiki

healthy=0
for _ in $(seq 1 60); do
  if curl -fsS -o /dev/null -m 10 http://127.0.0.1:3000/; then healthy=1; break; fi
  sleep 2
done
if [ "$healthy" != 1 ]; then
  echo "!! $SHA did not come up; rolling back to ${PREV:-nothing}" >&2
  if [ -n "$PREV" ] && [ "$PREV" != "$REL" ]; then
    ln -sfn "$PREV" "$BASE/current"
    sudo /usr/bin/systemctl restart halleywiki
  fi
  exit 1
fi

# The edge caches HTML; purge so the new deploy shows at once (optional).
if [ -n "${CF_ZONE_ID:-}" ] && [ -n "${CF_API_TOKEN:-}" ]; then
  curl -fsS -X POST "https://api.cloudflare.com/client/v4/zones/$CF_ZONE_ID/purge_cache" \
    -H "Authorization: Bearer $CF_API_TOKEN" -H "Content-Type: application/json" \
    --data '{"purge_everything":true}' >/dev/null && echo "Cloudflare cache purged"
fi

# Keep the newest $KEEP releases, never the live one.
LIVE="$(readlink -f "$BASE/current")"
ls -1dt "$BASE"/releases/*/ | tail -n +$((KEEP + 1)) | while read -r old; do
  old="${old%/}"
  [ "$old" = "$LIVE" ] && continue
  git -C "$BASE/repo" worktree remove --force "$old" 2>/dev/null || rm -rf "$old"
done
git -C "$BASE/repo" worktree prune

echo "Deployed $SHA"
