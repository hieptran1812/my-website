# Self-hosting halleywiki.com on Oracle Cloud Always Free

Next.js runs with `next start` behind Caddy on one VM, with Cloudflare in front.
There is no ISR or CPU quota, the markdown is read from disk, and the SQLite
database (comments, reactions, shares) persists across deploys.

Deploy flow: push to `main` → `Build-time generated files` (CI builds the
indexes into R2) → `Deploy to VPS` SSHes in → `deploy.sh <sha>` builds a new
release, switches `current`, restarts, health-checks, rolls back on failure.

## 1. Create the VM (Oracle console)

- Compute → Instances → Create. Image **Ubuntu 24.04** (Canonical), shape
  **VM.Standard.A1.Flex**, **4 OCPU / 24 GB** (the Always Free maximum).
  Boot volume 100 GB. Paste your SSH public key.
  If you get "Out of capacity", try another availability domain or retry later.
- Networking → the instance's VCN → Security List → add Ingress rules:
  TCP 80 and TCP 443 from `0.0.0.0/0`.
- Recommended: upgrade the account to **Pay As You Go**. Always Free resources
  stay free, and Oracle stops reclaiming instances it considers idle.

## 2. Bootstrap the VM

```bash
ssh ubuntu@<VM_IP>
git clone https://github.com/<you>/my-website.git /tmp/site
sudo bash /tmp/site/deploy/vps/setup.sh https://github.com/<you>/my-website.git
```

The repo is public, so the HTTPS URL clones without credentials.

## 3. Secrets

```bash
sudo -u halley nano /srv/halleywiki/shared/env
```

Copy the values from Vercel → Project → Settings → Environment Variables.
`DATABASE_URL` stays as in the template.

## 4. Cloudflare

1. DNS: `A halleywiki.com → <VM_IP>` and `A www → <VM_IP>`, both **Proxied**.
2. SSL/TLS → Overview → **Full (strict)**.
3. SSL/TLS → Origin Server → Create Certificate (halleywiki.com, *.halleywiki.com).
   On the VM, save the two parts as `/etc/caddy/origin.pem` and
   `/etc/caddy/origin-key.pem` (`chmod 640`, `chown root:caddy`), then
   `sudo systemctl reload caddy`.
4. Optional, takes load off the VM: Caching → Cache Rules → hostname is
   `halleywiki.com` AND URI path does not start with `/api/` →
   **Eligible for cache**, Edge TTL: use cache-control header.
   With that, fill `CF_ZONE_ID` and `CF_API_TOKEN` in `shared/env` so each deploy purges the cache.

## 5. First deploy (by hand)

```bash
sudo -u halley /srv/halleywiki/deploy.sh origin/main
```

The first run takes a while (npm ci + next build). `curl -I http://127.0.0.1:3000`
on the VM, then open https://halleywiki.com.

## 6. Automatic deploys from GitHub

On your machine:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/halleywiki_deploy -N ''
ssh-keyscan <VM_IP>          # → VPS_KNOWN_HOSTS
```

On the VM, append `~/.ssh/halleywiki_deploy.pub` to
`/home/halley/.ssh/authorized_keys`.

GitHub → repo → Settings → Secrets → Actions:
`VPS_HOST` (VM IP), `VPS_SSH_KEY` (the private key), `VPS_KNOWN_HOSTS` (the keyscan output).

## 7. Leave Vercel

Once halleywiki.com serves from the VM, disconnect the Git repository in the
Vercel project (Settings → Git) so pushes stop creating deployments there.

## Operations

| Task | Command (on the VM) |
| --- | --- |
| Logs | `journalctl -u halleywiki -f` |
| Restart | `sudo systemctl restart halleywiki` |
| Roll back | `sudo -u halley /srv/halleywiki/deploy.sh <older-sha>` (rebuild skipped if that release is still on disk) |
| Back up the DB | `sqlite3 /srv/halleywiki/shared/data/prod.db ".backup /tmp/prod.db"` |

Note: `vercel.json` declares a cron for `/api/cron/cleanup`, but that route does
not exist in the codebase, so there is nothing to port.
