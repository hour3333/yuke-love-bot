# 💕 Yuke's Love Companion for Ling 💕

An intelligent, caring private companion bot created by Yuke specifically for his girlfriend Ling (Lingling). Powered by Google Gemini AI with multi-turn memory, persistent PostgreSQL or SQLite storage, emotional distress detection, scheduled milestone greetings, and study PDF exports.

---

## 🌟 Bot Architecture

The project has been refactored into a clean, modular, and maintainable architecture:

* **`config.py`**: Centralized configuration, environment variable loading via `python-dotenv`, user IDs, model lists, scheduled dates, and the full "Mini Yuke" persona system prompt.
* **`database.py`**: Persistent recent messages, canonical long-term facts, daily and progressive summaries, embeddings, and clear markers. Database failures are surfaced; the bot does not silently fall back to RAM-only storage.
* **`ai_service.py`**: Gemini chat and model fallback, ranked bounded memory retrieval, progressive summarization, multimodal image and voice processing, emotional distress detection, and PDF generation.
* **`bot.py`**: Telegram application initialization, private-chat and user-ID access checks, command and message handlers, cron scheduler, and health check web server.
* **`tests/test_bot.py`**: Automated unit tests for access control, persistent database behavior, memory clearing, logging, regex patterns, and milestone math.

### Memory behavior

The bot keeps a configurable rolling window of up to 50 recent turns (30 by default), then builds a separate bounded reference section from relevant durable facts, recent activity, summaries, and semantic-search results. Memory candidates are ranked by semantic similarity, importance/confidence, recency, and entity match. Facts use stable subject keys and person associations; repeated mentions update confidence and mention counts, while explicit corrections preserve the previous value and replace the current one.

After at least 25 messages are old enough to fall outside the recent window, the bot summarizes a chunk of up to 50 older messages. This runs in the background and advances only after a successful summary. Existing messages, unique embeddings, daily summaries, and legacy facts are retained and remain eligible for retrieval. New canonical fact and progressive-summary tables are created additively by `init_db()`; the bot does not backfill all historic messages into canonical facts.

Each Telegram message now has at most one semantic embedding. Startup removes duplicate derived vectors left by older scheduling paths, preserves the original messages, and enforces uniqueness for future writes. Semantic retrieval also filters duplicate message IDs so legacy rows cannot crowd out distinct results.

---

## 🔒 Telegram User ID Identity System & Privacy

The bot identifies users strictly by their immutable Telegram `user_id` (`update.effective_user.id`), not by first/last names or usernames:

* **Owner (`owner`)**: Configured via `OWNER_USER_ID` (Default: `5350669125`)
* **Girlfriend (`girlfriend`)**: Configured via `GIRLFRIEND_USER_ID` (Default: `1249877933`)
* **Unknown (`unknown`)**: Anyone else attempting to interact with private commands receives:
  `"Sorry, this is a private bot. ❤️"`
  No private data, names, or relationship details are disclosed.

---

## 📋 Commands by Role

| Command | Allowed Role | Description |
| :--- | :--- | :--- |
| `/myid` | Everyone in a private DM | Shows your Telegram `user_id` and detected role for setup/debugging |
| `/start` | Owner / Girlfriend | Tailored greeting dashboard matching your user role |
| `/help` | Owner / Girlfriend | Role-appropriate command list |
| `/report` or `/ling` | Owner only | Yuke gets an intelligent emotional status & mood summary of Ling |
| `/status` | Owner only | Shows bot uptime, polling, scheduler, storage, and active AI model status |
| `/callyuke` | Girlfriend only | Ling notifies Yuke that she wants him to call her |
| `/miss` | Owner / Girlfriend | Sends "I miss you" to the other partner |
| `/pdf` | Owner / Girlfriend | Exports recent chat notes, solutions, or explanations as a styled PDF |
| `/yuke` | Owner / Girlfriend | Reminds Ling how much Yuke loves and values her |
| `/cheer` | Owner / Girlfriend | Comforting words and encouragement when feeling down or stressed |
| `/memory` | Owner / Girlfriend | Revisits special memories from their relationship |
| `/website` | Owner / Girlfriend | Link to their custom 1-Year Anniversary website |
| `/clear` | Owner / Girlfriend | Hides earlier messages, memories, summaries, profiles, moods, and embeddings from future retrieval; old database rows are retained |

---

## ⚙️ Setup & Local Run Instructions

### 1. Prerequisites
- Python 3.10+ (macOS, Linux, or Windows)
- Telegram Bot Token (from [@BotFather](https://t.me/BotFather))
- Google Gemini API Key (from [Google AI Studio](https://aistudio.google.com/apikey))

### 2. Installation

```bash
# Clone the repository
git clone https://github.com/hour3333/yuke-love-bot.git
cd yuke-love-bot

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements-dev.txt
```

### 3. Configure Environment Variables

Create a `.env` file in the project root and fill in your keys:

```bash
${EDITOR:-nano} .env
```

Edit `.env`:
```env
TELEGRAM_BOT_TOKEN="your_telegram_bot_token"
GEMINI_API_KEY="your_gemini_api_key"
GEMINI_MODEL="gemini-3.8-flash"
# Optional: omit this to use local SQLite, or set a real PostgreSQL URL.
# DATABASE_URL="postgresql://user:pass@host/db?sslmode=require"
PORT=10000
DROP_PENDING_UPDATES=false
```

`DATABASE_URL` is optional for local development. Without it, the bot stores data persistently in `data/bot_memory.db` using SQLite. PostgreSQL is recommended for production. Set `SQLITE_DB_PATH` only when you need to place the SQLite file elsewhere.

The default AI model is Gemini 3.8 Flash, with other supported models as fallbacks. Gemini 4 Argon (`gemini-4-argon`) is supported when `GEMINI_MODEL` is set to that ID, but it requires a paid Gemini API project; it has no free-tier quota. The current `google-genai` dependency supports Argon and its latest continuation behavior. If Telegram polling returns a conflict, check that only one running service is polling with this bot token. `/status` reports recent conflicts to the owner. Pending Telegram updates are preserved at startup by default; set `DROP_PENDING_UPDATES=true` only when you intentionally want to discard them.

`OWNER_USER_ID` and `GIRLFRIEND_USER_ID` optionally override the existing numeric Telegram ID defaults. Use Telegram numeric IDs; usernames and display names do not grant access.

Memory controls (all optional; shown with defaults):

```env
MAX_HISTORY_MESSAGES=30
MAX_HISTORY_CONTEXT_TOKENS=3000
MEMORY_CONTEXT_MAX_TOKENS=1400
MEMORY_CONSOLIDATION_THRESHOLD=25
SEMANTIC_SEARCH_CANDIDATE_LIMIT=5000
MEMORY_IMPORTANCE_THRESHOLD=0.55
MEMORY_DEBUG_SCORES=false
```

`MAX_HISTORY_MESSAGES` accepts 10–50. `MEMORY_CONTEXT_MAX_TOKENS` and `MAX_HISTORY_CONTEXT_TOKENS` are approximate character-based budgets (about four characters per token). Consolidation runs once enough older messages accumulate. `MEMORY_DEBUG_SCORES=true` logs IDs and scores only, never memory text.

Never commit `.env` or copy it into a Docker image. The repository includes `.gitignore` and `.dockerignore` rules for secrets, local databases, and logs. Bot logs contain operational metadata only; they must not contain private messages or memory content.

Private-history, memory, report, and AI conversation features are available only to configured users in a private Telegram chat with the bot. Group, supergroup, and channel updates are rejected for privacy.

Conversation text, relevant retrieved history and stored facts, and submitted photos or voice messages are sent to Google Gemini when needed for replies, memory extraction or correction, summaries, or embeddings. Only send content that is appropriate for processing by that service; this project does not control or make claims about Google's data retention.

Voice messages are transcribed by Gemini while it writes the reply. The transcript (not the audio) is saved as that turn's message, so it is remembered, searched, and analyzed for facts, mood, and distress the same way as typed text. `/clear` hides transcripts like any other message.

Scheduled messages (greetings, affirmations, anniversaries, birthdays, and the weekly report) retry up to three times if Gemini fails. If every attempt fails, the message is skipped and the owner gets a short private notice instead of the partner receiving an error reply. A job that was due while the computer was asleep still runs if it is less than an hour late.

When distress detection triggers, the bot privately sends the configured owner a generic check-in alert. The alert contains neither the original message nor a model-generated summary.

The added SQLite tables are created automatically without altering or deleting existing records. The current local SQLite file was backed up before this change. Before deploying to PostgreSQL, take a provider snapshot or database backup; deployment startup will create the new tables. `/clear` hides pre-clear canonical facts, summaries, embeddings, and message records from future context while retaining their rows.

### 4. Run Automated Tests

```bash
pytest tests/
```

### 5. Start the Bot

```bash
# Direct run:
python bot.py

# Or using the start script:
./start.sh
```

### Keep the bot running on macOS

Keep the project in a normal user-owned folder such as `~/Projects/yuke-love-bot`; macOS may deny background LaunchAgents access to protected folders such as Desktop. To start the bot when you log in and have macOS restart it after a crash, install the LaunchAgent from the project folder:

```bash
./launchd/install.sh
launchctl print "gui/$(id -u)/com.yuke.lovebot"
```

The service reads `.env` through `start.sh`, retries after failures, and writes fresh logs under `logs/`. It runs while this Mac is awake and your user session is logged in.

---

## 🖥️ Deployment (this Mac, launchd)

The live bot runs as the launchd service `com.yuke.lovebot` from `~/projects/yuke-love-bot`, which is a git checkout of this repo with its own `.env`, `venv/`, `data/` (the live database) and `logs/`. Never edit code there. Commit here, then run:

```bash
scripts/deploy_local.sh
```

It checks out this repo's committed `HEAD` in the live folder, runs the tests with the live venv, and restarts the service. If the tests fail it restores the previous version and leaves the running bot alone. `.env`, `venv/`, `data/` and `logs/` are never touched.

Only run one copy of the bot per Telegram token: if the Render service below is also running, both poll Telegram (conflicts) and both send the scheduled messages.

---

## 🚀 Deployment (Render Free Web Service)

This repository includes a health check web server on `PORT` (`/` and `/healthz`) and a readiness endpoint at `/readyz` that reports whether Telegram polling is running without a recent conflict. Render's free web services sleep after 15 minutes without inbound traffic; Telegram polling does not count as inbound traffic. The bot can pause until an HTTP request wakes the service. Free services also have an ephemeral filesystem, so SQLite data can be lost on spin-down, restart, or redeploy. Use PostgreSQL through `DATABASE_URL` if chat history must survive those events.

- **Build Command**: `pip install -r requirements.txt`
- **Start Command**: `python bot.py`
- Set `TELEGRAM_BOT_TOKEN` and `GEMINI_API_KEY` in the Render Dashboard. `DATABASE_URL` is optional; set it to use PostgreSQL for persistent chat history.

For production, configure PostgreSQL through `DATABASE_URL`. If using SQLite in Docker, mount persistent storage at `/app/data`; container-local storage can be lost when a container is replaced.

### Docker

Build an image without local databases, logs, or `.env` files:

```bash
docker build -t yuke-love-bot .
```

Run with a named volume for SQLite persistence:

```bash
docker run --env-file .env -v bot_data:/app/data yuke-love-bot
```

To use PostgreSQL instead, set `DATABASE_URL` in `.env`; PostgreSQL takes priority over SQLite.

---

Made with love by Yuke for Lingling 💕
