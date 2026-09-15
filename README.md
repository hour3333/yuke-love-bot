# 💕 Yuke's Love Bot for Ling 💕

A Telegram bot that expresses Yuke's heartfelt feelings to Ling whenever she sends a message. Powered by Gemini AI for natural, romantic responses.

## Setup

### 1. Create a Telegram Bot

1. Open Telegram and search for **@BotFather**
2. Send `/newbot`
3. Follow the prompts to name your bot (e.g., "Yuke Loves Ling Bot")
4. Copy the **bot token** you receive

### 2. Get a Gemini API Key

1. Go to [Google AI Studio](https://aistudio.google.com/apikey)
2. Create an API key
3. Copy it

### 3. Install Dependencies

```bash
cd yuke-love-bot
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 4. Set Environment Variables

```bash
export TELEGRAM_BOT_TOKEN="your-telegram-bot-token-here"
export GEMINI_API_KEY="your-gemini-api-key-here"
# Optional: choose another Gemini model
export GEMINI_MODEL="gemini-3.5-flash-lite"
```

Never commit or place real keys in `start.sh`. If a key has been exposed, revoke
it in Telegram BotFather or Google AI Studio and create a replacement.

### 5. Run the Bot

```bash
python bot.py
```

Alternatively, use the included launcher after exporting the variables above:

```bash
./start.sh
```

The bot is intentionally restricted to the configured Ling and Yuke chat IDs.

## Usage

Once the bot is running, Ling can:

- `/start` — Get a welcome message
- `/help` — See available commands
- `/feelings` — Get a special love message
- **Send any message** — The bot will respond with Yuke's romantic feelings

## Example

**Ling:** "Do you love me?"

**Bot:** "More than you'll ever know, my love. Every morning I wake up grateful that you're in my life. You're not just my girlfriend — you're my best friend, my comfort, and my entire world 💕"

---

Made with love by Yuke 💕
