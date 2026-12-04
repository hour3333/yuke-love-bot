#!/usr/bin/env bash
# 💕 Yuke's Love Bot - Startup Script
# Loads credentials from .env in this folder or from exported environment variables.

set -euo pipefail

BOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$BOT_DIR"

# Load local settings before checking required credentials.
if [[ -f ".env" ]]; then
    set -a
    . ./.env
    set +a
fi

: "${TELEGRAM_BOT_TOKEN:?Set TELEGRAM_BOT_TOKEN in .env or the environment}"
: "${GEMINI_API_KEY:?Set GEMINI_API_KEY in .env or the environment}"

if [[ -x "venv/bin/python" ]]; then
    PYTHON="venv/bin/python"
else
    PYTHON="python3"
fi

# On macOS, keep the Mac from idle-sleeping while the bot runs. A sleeping Mac
# only wakes for a few seconds every 15+ minutes, so messages would be answered
# minutes to hours late. caffeinate's hold ends when the bot exits.
# (-i: no idle sleep; -s: no system sleep while on power. Closing the lid on
# battery still sleeps the Mac.)
if [[ "$(uname)" == "Darwin" ]] && command -v caffeinate >/dev/null 2>&1; then
    exec caffeinate -i -s "$PYTHON" bot.py
fi

exec "$PYTHON" bot.py
