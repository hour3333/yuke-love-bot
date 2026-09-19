# 💕 Yuke's Love Companion for Ling 💕

An intelligent, caring private companion bot created by Yuke specifically for his girlfriend Ling (Lingling). Powered by Google Gemini AI with multi-turn memory, persistent cloud storage (PostgreSQL), emotional distress detection, scheduled milestone greetings, and study PDF exports.

---

## 🌟 Bot Architecture

The project has been refactored into a clean, modular, and maintainable architecture:

* **`config.py`**: Centralized configuration, environment variable loading via `python-dotenv`, user IDs, model lists, scheduled dates, and the full "Miu" persona system prompt.
* **`database.py`**: Persistent conversation history, learned user facts, mood logging, and chat clearing markers with automatic in-memory fallback.
* **`ai_service.py`**: Gemini 2.5/2.0 API interaction, multimodal vision and voice processing, emotional distress detection, background fact extraction, and PDF generation.
* **`bot.py`**: Telegram application initialization, access control decorator (`@authorized_only`), command and message handlers, cron scheduler, and health check web server.
* **`tests/test_bot.py`**: Automated unit tests for configuration, database fallbacks, memory clearing, regex patterns, and milestone math.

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
| `/myid` | Everyone | Shows your real Telegram `user_id` and detected role for setup/debugging |
| `/start` | Owner / Girlfriend | Tailored greeting dashboard matching your user role |
| `/help` | Owner / Girlfriend | Role-appropriate command list |
| `/report` or `/ling` | Owner only | Yuke gets an intelligent emotional status & mood summary of Ling |
| `/callyuke` | Girlfriend only | Ling notifies Yuke that she wants him to call her |
| `/miss` | Owner / Girlfriend | Sends "I miss you" to the other partner |
| `/pdf` | Owner / Girlfriend | Exports recent chat notes, solutions, or explanations as a styled PDF |
| `/yuke` | Owner / Girlfriend | Reminds Ling how much Yuke loves and values her |
| `/cheer` | Owner / Girlfriend | Comforting words and encouragement when feeling down or stressed |
| `/memory` | Owner / Girlfriend | Revisits special memories from their relationship |
| `/website` | Owner / Girlfriend | Link to their custom 1-Year Anniversary website |
| `/clear` | Owner / Girlfriend | Starts a fresh conversation window without deleting persistent memories |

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
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

Edit `.env`:
```env
TELEGRAM_BOT_TOKEN="your_telegram_bot_token"
GEMINI_API_KEY="your_gemini_api_key"
DATABASE_URL="postgresql://user:pass@host/db?sslmode=require"
PORT=10000
LOCAL_RUN=true
```

*(Note: `DATABASE_URL` is optional for local development. If omitted, the bot runs with automatic in-memory storage).*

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

---

## 🚀 Deployment (Render Free Web Service)

This repository includes a built-in lightweight health check web server on `PORT` (`/` and `/healthz`) so that it can run on Render's Web Service tier without sleeping or failing health checks.

- **Build Command**: `pip install -r requirements.txt`
- **Start Command**: `python bot.py`
- Set environment variables in the Render Dashboard (`TELEGRAM_BOT_TOKEN`, `GEMINI_API_KEY`, `DATABASE_URL`).

---

Made with love by Yuke for Lingling 💕
