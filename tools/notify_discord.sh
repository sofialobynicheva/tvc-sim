#!/usr/bin/env bash
# Post a short message (and optionally up to a few images) to the Discord webhook in .env.
# Usage: tools/notify_discord.sh "message text" [image1.png image2.png ...]
# .env line format accepted: DISCORD_WEBHOOK_URL=... or DISCORD_WEBHOOK_URL: ...
set -euo pipefail
cd "$(dirname "$0")/.."
URL=$(sed -nE 's/^[[:space:]]*DISCORD_WEBHOOK_URL[[:space:]]*[:=][[:space:]]*"?([^"[:space:]]+)"?.*/\1/p' .env | head -n1)
if [ -z "$URL" ]; then echo "No DISCORD_WEBHOOK_URL in .env" >&2; exit 1; fi
MSG="$1"; shift
ARGS=(--form-string "content=${MSG:0:1990}")
i=0
for f in "$@"; do ARGS+=(-F "files[$i]=@$f"); i=$((i+1)); done
code=$(curl -sS -o /dev/null -w '%{http_code}' "${ARGS[@]}" "$URL")
echo "Discord HTTP $code"
[[ "$code" == 2* ]]
