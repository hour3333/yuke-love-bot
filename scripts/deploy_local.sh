#!/usr/bin/env bash
# Deploy the committed code in this repo to the launchd-run bot folder.
#
# The bot runs from LIVE_DIR (its own .env, venv/, data/ and logs/ stay there and
# are never touched). LIVE_DIR is a git checkout of this repo, so deploying is
# just: fetch this repo's HEAD, check it out, run the tests, restart the service.
# If the tests fail, the previous version is restored and the bot is not restarted.
#
# Usage: scripts/deploy_local.sh
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LIVE_DIR="${LIVE_DIR:-$HOME/projects/yuke-love-bot}"
SERVICE="${SERVICE:-com.yuke.lovebot}"

if ! git -C "$REPO_DIR" diff --quiet HEAD --; then
    echo "✋ Uncommitted changes in $REPO_DIR — commit them first so the live bot matches git." >&2
    exit 1
fi
[[ -d "$LIVE_DIR/.git" ]] || { echo "✋ $LIVE_DIR is not a git checkout." >&2; exit 1; }
[[ -x "$LIVE_DIR/venv/bin/python" ]] || { echo "✋ $LIVE_DIR/venv is missing." >&2; exit 1; }

previous="$(git -C "$LIVE_DIR" rev-parse HEAD)"
git -C "$LIVE_DIR" fetch --quiet "$REPO_DIR" HEAD
target="$(git -C "$LIVE_DIR" rev-parse FETCH_HEAD)"
echo "→ Deploying $(git -C "$REPO_DIR" log --oneline -1 HEAD)"
git -C "$LIVE_DIR" checkout --quiet --force --detach "$target"

if ! (cd "$LIVE_DIR" && venv/bin/python -m pytest -q -p no:cacheprovider tests); then
    echo "✗ Tests failed — restoring $previous and leaving the running bot alone." >&2
    git -C "$LIVE_DIR" checkout --quiet --force --detach "$previous"
    exit 1
fi

launchctl kickstart -k "gui/$(id -u)/$SERVICE"
echo "✓ Deployed $target and restarted $SERVICE"
