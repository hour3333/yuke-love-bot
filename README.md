# 💕 Yuke's Love Bot for Ling 💕

A Telegram bot that expresses Yuke's heartfelt feelings to Ling whenever she sends a message. Powered by the OpenAI API for natural, romantic responses.

## Setup

### 1. Create a Telegram Bot

1. Open Telegram and search for **@BotFather**
2. Send `/newbot`
3. Follow the prompts to name your bot (e.g., "Yuke Loves Ling Bot")
4. Copy the **bot token** you receive

### 2. Get an OpenAI API Key

1. Go to [OpenAI API keys](https://platform.openai.com/api-keys)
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
export OPENAI_API_KEY="your-openai-api-key-here"
# Optional: choose another OpenAI model
export OPENAI_MODEL="gpt-5.6-luna"
```

Never commit or place real keys in `start.sh`. If a key has been exposed, revoke
it in Telegram BotFather or the OpenAI Platform and create a replacement.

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
