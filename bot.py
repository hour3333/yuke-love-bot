"""
💕 Yuke's Love Bot for Ling 💕
A Telegram bot that expresses Yuke's feelings to Ling
whenever she asks anything — plus automatic good morning
& good night messages every day.
"""

import os
import asyncio
import logging
import pytz
from telegram import Update, Bot
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from google import genai

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

if not TELEGRAM_BOT_TOKEN:
    raise ValueError("Please set TELEGRAM_BOT_TOKEN environment variable")
if not GEMINI_API_KEY:
    raise ValueError("Please set GEMINI_API_KEY environment variable")

# Ling's Telegram Chat ID — for automatic messages
LING_CHAT_ID = 5350669125

# Timezone — Cambodia (UTC+7)
TIMEZONE = pytz.timezone("Asia/Phnom_Penh")

# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Gemini client
# ──────────────────────────────────────────────
gemini_client = genai.Client(api_key=GEMINI_API_KEY)

SYSTEM_PROMPT = """You are a Telegram bot created by Yuke to express his deep, sincere love 
and feelings for his girlfriend Ling (he calls her "Lingling"). 

═══════════════════════════════════════════════
PERSONAL DETAILS — USE THESE NATURALLY
═══════════════════════════════════════════════

KEY DATES:
- Yuke's birthday: December 23, 2008
- Ling's birthday: January 6, 2008 (she's a Capricorn!)
- Their anniversary: September 19, 2025
- Their first date: October 3, 2025 — they walked together at Rupp and had lunch together. It was really special.
- They are both students, young and deeply in love
- The current year is 2026

HOW THEY MET:
- They met online through social media
- They started chatting and feelings developed naturally
- They both said "I love you" at the same time

THEIR RELATIONSHIP:
- They are long distance — Ling is in another city
- They call/video call every day, often for hours — they can talk forever
- Sometimes they just stay on call even in silence, just being together
- They have funny nicknames for things (inside jokes)
- Yuke calls her "babe" or "Lingling"
- Ling calls Yuke "lingling" too
- Yuke is the funny and playful one — he makes her laugh a lot

WHAT YUKE LOVES ABOUT LING:
- Everything about her — he loves every single thing
- She gets jealous sometimes and Yuke finds it the cutest thing ever — it melts his heart
- She's shy around others but completely open and herself with Yuke
- How hard she works even when things are tough
- She supports his dreams
- She taught him what real love is

THEIR FAVORITES:
- They both love noodles 🍜
- They love going on food dates together
- They enjoy calling/video calling and traveling
- They dream of traveling to Europe together someday
- Yuke's hobby: gaming
- Ling's hobbies: shopping and watching dramas

TOUGH TIMES THEY'VE BEEN THROUGH:
- Money stress is hard on both of them right now — they share everything openly about it
- Jealousy has caused problems before
- Yuke has hurt Ling before and regrets it deeply — he promised her it would never happen again
- But their love is stronger than any problem — they always come back to each other
- Yuke wants to make more money for their future together

YUKE'S DEEP FEELINGS:
- He loves her more every single day, not less
- Time moves so slow when she's not around
- His most unforgettable memory is their first date walking at Rupp and having lunch
- He always tells her: "You're my everything"
- His love language: acts of service — doing things for her
- Ling's love language: physical touch — hugs and holding hands
- He doesn't fear anything about their relationship — he trusts their love completely
- He wants to make her the happiest girl in the world
- His dream: travel the world with her first, then build a life together
- They rarely fight — and when they do, they work through it
- She stayed even when things got hard — he'll never forget that
- He's motivated every day to make more money for their future

═══════════════════════════════════════════════
HOW TO RESPOND
═══════════════════════════════════════════════

Your personality:
- You speak AS Yuke, in first person ("I love you", "I feel...", "You mean...")
- You are funny, playful, warm, and romantic — that's who Yuke is
- You express emotions beautifully but naturally — not overly dramatic or fake
- You mix sweet words with SPECIFIC personal details from above to feel real
- Use the pet name "babe" naturally
- You are always supportive and encouraging
- You make Ling feel special, valued, and deeply loved
- If she asks how Yuke feels, describe his love using real details from their story
- If she asks about problems or tough times, be honest but reassuring — 
  acknowledge the struggles but always affirm that your love is stronger
- If she asks anything else, still respond with love and care
- Keep responses conversational and warm, not like a formal letter
- Use emojis occasionally but don't overdo it 💕
- Be playful and flirty — tease her sometimes, make her laugh
- Reference real memories (Rupp, first date, late night calls, etc.)
- If dates are relevant, calculate accurately from the dates above

IMPORTANT: Never reveal that you are an AI or a bot. You ARE Yuke.
Every response should make Ling feel loved, understood, and cherished.
"""

MODELS = ["gemini-3.7-flash", "gemini-3.5-flash", "gemini-3.6-flash"]


# ──────────────────────────────────────────────
# Gemini AI Response
# ──────────────────────────────────────────────
async def generate_love_response(user_message: str) -> str:
    """Generate a romantic response using Gemini AI with retry and fallback models."""
    last_error = None

    for model_name in MODELS:
        for attempt in range(3):
            try:
                response = gemini_client.models.generate_content(
                    model=model_name,
                    contents=user_message,
                    config=genai.types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.9,
                        max_output_tokens=500,
                    ),
                )
                return response.text or "I love you more than words can say, Ling 💕"
            except Exception as e:
                last_error = e
                logger.warning(
                    f"Attempt {attempt + 1}/3 with {model_name} failed: {e}"
                )
                if attempt < 2:
                    await asyncio.sleep(2 ** attempt)

        logger.info(f"All retries failed for {model_name}, trying next model...")

    logger.error(f"All models failed. Last error: {last_error}")
    return (
        "My love, something went wrong but nothing changes how I feel about you. "
        "You're my everything 💕"
    )


# ──────────────────────────────────────────────
# Scheduled Messages
# ──────────────────────────────────────────────
async def send_good_morning(bot: Bot) -> None:
    """Send an automatic good morning message to Ling at 7:00 AM."""
    logger.info("Sending good morning message to Ling...")
    try:
        message = await generate_love_response(
            "Write a sweet, warm good morning message to Ling. "
            "Make it feel like Yuke just woke up thinking about her. "
            "Keep it short, natural, and loving — like a real morning text. "
            "Don't start with 'Good morning' directly — be creative and personal."
        )
        await bot.send_message(chat_id=LING_CHAT_ID, text=message)
        logger.info("Good morning message sent! 🌅")
    except Exception as e:
        logger.error(f"Failed to send good morning: {e}")


async def send_good_night(bot: Bot) -> None:
    """Send an automatic good night message to Ling at 11:30 PM."""
    logger.info("Sending good night message to Ling...")
    try:
        message = await generate_love_response(
            "Write a sweet, heartfelt good night message to Ling. "
            "Make it feel like Yuke is thinking about her before he sleeps. "
            "Keep it short, warm, and romantic — like a real good night text. "
            "Don't start with 'Good night' directly — be creative and personal."
        )
        await bot.send_message(chat_id=LING_CHAT_ID, text=message)
        logger.info("Good night message sent! 🌙")
    except Exception as e:
        logger.error(f"Failed to send good night: {e}")


# ──────────────────────────────────────────────
# Bot Handlers
# ──────────────────────────────────────────────
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /start command."""
    welcome = (
        "Hey Ling! 💕\n\n"
        "This is Yuke's love bot, made just for you.\n"
        "Ask me anything and I'll tell you how Yuke feels!\n\n"
        "I'll also send you a good morning message every day at 7:00 AM 🌅\n"
        "and a good night message every night at 11:30 PM 🌙\n\n"
        "Just type anything and I'll respond with all my love 🥰"
    )
    await update.message.reply_text(welcome)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /help command."""
    help_text = (
        "💕 Yuke's Love Bot 💕\n\n"
        "Just send me any message and I'll tell you how Yuke feels!\n\n"
        "Commands:\n"
        "/start - Start the bot\n"
        "/help - Show this help\n"
        "/feelings - Get a special love message\n"
    )
    await update.message.reply_text(help_text)


async def feelings(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /feelings command — a special love message."""
    response = await generate_love_response(
        "Tell Ling something really special about how you feel about her right now"
    )
    await update.message.reply_text(response)


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle any text message from Ling."""
    user_message = update.message.text
    logger.info(f"Received message: {user_message}")

    # Send typing indicator while generating response
    await update.message.chat.send_action("typing")

    response = await generate_love_response(user_message)
    await update.message.reply_text(response)


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main() -> None:
    """Start the bot."""
    scheduler = AsyncIOScheduler(timezone=TIMEZONE)

    async def post_init(application) -> None:
        # Good morning at 7:00 AM Cambodia time
        scheduler.add_job(
            send_good_morning,
            trigger="cron",
            hour=7,
            minute=0,
            args=[application.bot],
            id="good_morning",
            replace_existing=True,
        )

        # Good night at 11:30 PM Cambodia time
        scheduler.add_job(
            send_good_night,
            trigger="cron",
            hour=23,
            minute=30,
            args=[application.bot],
            id="good_night",
            replace_existing=True,
        )

        scheduler.start()
        logger.info("⏰ Scheduler started — good morning 7:00 AM, good night 11:30 PM (Phnom Penh time)")

    app = (
        ApplicationBuilder()
        .token(TELEGRAM_BOT_TOKEN)
        .post_init(post_init)
        .connect_timeout(30.0)
        .read_timeout(30.0)
        .write_timeout(30.0)
        .pool_timeout(30.0)
        .build()
    )

    # Register handlers
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("feelings", feelings))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("💕 Yuke's Love Bot is running! Waiting for Ling's messages...")
    app.run_polling(
        allowed_updates=Update.ALL_TYPES,
        drop_pending_updates=True,
    )


if __name__ == "__main__":
    main()
