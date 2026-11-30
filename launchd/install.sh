#!/usr/bin/env bash
# Install this bot as a macOS LaunchAgent so it starts at login and restarts
# after an unexpected exit.

set -euo pipefail

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "This installer requires macOS launchd." >&2
    exit 1
fi

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
START_SCRIPT="$PROJECT_DIR/start.sh"
ENV_FILE="$PROJECT_DIR/.env"
LAUNCH_AGENTS_DIR="$HOME/Library/LaunchAgents"
PLIST_PATH="$LAUNCH_AGENTS_DIR/com.yuke.lovebot.plist"
LOG_DIR="$PROJECT_DIR/logs"

if [[ ! -x "$START_SCRIPT" ]]; then
    echo "Bot startup script is missing or not executable: $START_SCRIPT" >&2
    exit 1
fi

if [[ ! -f "$ENV_FILE" ]]; then
    echo "Missing $ENV_FILE. Add TELEGRAM_BOT_TOKEN and GEMINI_API_KEY before installing." >&2
    exit 1
fi

mkdir -p "$LAUNCH_AGENTS_DIR" "$LOG_DIR"

/usr/bin/python3 - "$PROJECT_DIR" "$PLIST_PATH" <<'PY'
import plistlib
import sys
from pathlib import Path

project_dir = Path(sys.argv[1])
plist_path = Path(sys.argv[2])
log_dir = project_dir / "logs"

configuration = {
    "Label": "com.yuke.lovebot",
    "ProgramArguments": ["/bin/bash", str(project_dir / "start.sh")],
    "WorkingDirectory": str(project_dir),
    "RunAtLoad": True,
    "KeepAlive": True,
    "ThrottleInterval": 60,
    "StandardOutPath": str(log_dir / "bot.launchd.stdout.log"),
    "StandardErrorPath": str(log_dir / "bot.launchd.stderr.log"),
}

plist_path.write_bytes(plistlib.dumps(configuration, fmt=plistlib.FMT_XML, sort_keys=False))
PY

SERVICE_DOMAIN="gui/$(id -u)"
SERVICE_TARGET="$SERVICE_DOMAIN/com.yuke.lovebot"

if launchctl print "$SERVICE_TARGET" >/dev/null 2>&1; then
    launchctl bootout "$SERVICE_TARGET"
fi

launchctl bootstrap "$SERVICE_DOMAIN" "$PLIST_PATH"

for _ in {1..30}; do
    ACTIVE_COUNT="$(launchctl print "$SERVICE_TARGET" 2>/dev/null | awk '
        /resource coalition/ { exit }
        /active count =/ { print $NF; exit }
    ')"
    if [[ "${ACTIVE_COUNT:-0}" =~ ^[1-9][0-9]*$ ]]; then
        echo "Installed and started com.yuke.lovebot from: $PROJECT_DIR"
        echo "Logs: $LOG_DIR/bot.launchd.stdout.log and $LOG_DIR/bot.launchd.stderr.log"
        exit 0
    fi
    sleep 1
done

launchctl bootout "$SERVICE_TARGET" 2>/dev/null || true
echo "LaunchAgent loaded, but the bot did not stay active. Check: $LOG_DIR/bot.launchd.stderr.log" >&2
exit 1
