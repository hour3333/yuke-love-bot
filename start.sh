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

exec "$PYTHON" bot.py
