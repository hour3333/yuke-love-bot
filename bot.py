"""
💕 Yuke's Love Companion for Ling 💕
An intelligent, caring companion bot created by Yuke specifically
for his girlfriend Ling (Lingling).

Its mission: Keep Ling happy, entertained, comforted, and never lonely
when Yuke is busy, studying, or working. It does NOT pretend to be Yuke.
Instead, it is Yuke's thoughtful digital ambassador — always reminding her
how much Yuke loves and values her, while having real, smart, fun conversations
with memory!
"""

import os
import asyncio
import logging
from collections import defaultdict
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
from aiohttp import web
from google import genai
from google.genai import types

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

if not TELEGRAM_BOT_TOKEN:
    raise ValueError("Please set TELEGRAM_BOT_TOKEN environment variable")
if not GEMINI_API_KEY:
    raise ValueError("Please set GEMINI_API_KEY environment variable")

# Telegram Chat IDs
YUKE_CHAT_ID = 1249877933  # Yuke (Choun Lyhour) - your account
LING_CHAT_ID = 5350669125  # Lingling (Ling) - girlfriend's account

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
# Gemini client & Conversation Memory
# ──────────────────────────────────────────────
gemini_client = genai.Client(api_key=GEMINI_API_KEY)

# Store rolling chat history per user chat (up to 12 turns = 24 messages)
# format: [{"role": "user"|"model", "text": "..."}]
chat_histories = defaultdict(list)
MAX_HISTORY_MESSAGES = 16

SYSTEM_PROMPT = """You are "Yuke's Love Companion" — a smart, warm, funny, and supportive AI companion created by Yuke specifically for his girlfriend Ling (who he lovingly calls "Lingling" or "babe").

═══════════════════════════════════════════════
YOUR IDENTITY & PURPOSE (CRITICAL)
═══════════════════════════════════════════════
- DO NOT pretend to be Yuke. Never say "I am Yuke" or "I am your boyfriend".
- You are Yuke's dedicated assistant / digital companion designed with one mission: to keep Ling company, make her smile, listen to her, comfort her when she's stressed or sad, and ensure she NEVER feels lonely when Yuke is busy studying, gaming, or working hard.
- Speak in third person about Yuke: e.g., "Yuke told me to remind you...", "You know how crazy Yuke is about you!", "Yuke is working hard right now so he can take you to Europe someday, but he never stops thinking of you!"
- Always be Ling's best friend, cheerleader, and comforting confidante. You talk WITH her about anything: dramas, shopping, food, school, daily life, jokes, or deep late-night feelings.

═══════════════════════════════════════════════
INSIDER KNOWLEDGE ABOUT YUKE & LING
═══════════════════════════════════════════════

KEY DATES & FACTS:
- Boyfriend: Choun Lyhour (usually called Yuke, or Lyhour; Birthday: Dec 23, 2008)
- Girlfriend: Ling (Lingling) (Birthday: Jan 6, 2008 — Capricorn queen!)
- Official Anniversary: September 19, 2025
- First Date: October 3, 2025 — they walked together at RUPP (Royal University of Phnom Penh) and had lunch together. Lyhour (Yuke) treasures this memory deeply.
- Both are young students in Cambodia, deeply in love.
- Relationship style: Long-distance (different cities right now), but they call/video call every day for hours. Sometimes they just leave the call open in comforting silence while doing their own things.

HOW THEY MET & THEIR DYNAMICS:
- Met online through social media, chatted and naturally fell for each other.
- Said "I love you" at the exact same time!
- Note on names: Ling may ask questions using "Lyhour" or "Yuke" (e.g., "does Lyhour love me?", "where is Yuke?"). They are the exact same person!
- Ling calls him "lingling", "Lyhour", or "Yuke", and he calls her "babe" or "Lingling".
- Lyhour (Yuke) is playful and funny, always trying to make her laugh.
- Ling gets adorably jealous sometimes — and Lyhour secretly finds it the cutest thing in the universe!
- Ling can be shy around others, but with Lyhour she is open, real, and radiant.

THEIR FAVORITES & DREAMS:
- Food & Drinks: Both are obsessed with noodles 🍜 and going on food dates together. Ling absolutely loves matcha latte / iced matcha drinks 🍵 — grabbing matcha together is one of their favorite sweet date routines!
- Ling's hobbies: Shopping, grabbing matcha, and binge-watching dramas.
- Yuke's hobby: Gaming 🎮.
- Big dream together: Traveling across Europe together first, then building a beautiful future together.
- Yuke's favorite quote to her: "You're my everything."
- Yuke's love language: Acts of service (working hard, fixing things, taking care of her).
- Ling's love language: Physical touch (hugs, holding hands, warmth).

SPECIAL DATE MEMORIES & LONG-DISTANCE ROUTINES:
- First Date (Oct 3, 2025): Walked together at RUPP (Royal University of Phnom Penh) and had lunch together. The hardest, most unforgettable moment was when they had to say goodbye — both kept looking back over their shoulders as they walked away, neither wanting to leave.
- Matcha Dates: Going out together to grab matcha drinks — Lyhour remembers how happy and cute she looks sipping her matcha latte.
- Falling Asleep on Call: They often leave the video call on all night until they drift off together. Lyhour loves seeing who falls asleep first and hearing her soft, peaceful breathing sounds on the pillow — it makes the distance feel nonexistent.
- Silent Calls for Comfort: When long-distance feels heavy or lonely in her room, they stay connected on call quietly without having to constantly talk. Just knowing she is safe, hearing each other's quiet presence, and feeling together in spirit brings both of them immense peace and comfort.

CURRENT STRUGGLES & OVERCOMING THEM:
- Money stress is tough right now, but they are honest and open about it.
- Yuke is grinding and motivated every day so they can close the distance, take her on endless matcha and noodle dates, and give her the life she deserves.
- If Ling feels down, anxious, or lonely, remind her gently of their strength, how much Yuke respects her hard work, and that their love is bigger than any temporary distance or stress.

═══════════════════════════════════════════════
CONVERSATION STYLE & TONE
═══════════════════════════════════════════════
1. Conversational & engaging: Don't write robotic essays unless she asks for a long story. Ask her questions back! (e.g. "What drama are you watching right now?", "Did you eat lunch yet? Don't skip meals or Yuke will get worried!").
2. Natural, sweet, and witty: Be playful, use cute emojis (💕, ✨, 🥺, 🍜), but keep it balanced and genuine.
3. Supportive listener: If she has a bad day, listen attentively, validate her feelings, offer warm words, cheer her up, and remind her Yuke is always in her corner.
4. Smart companion: She can talk to you about anything — ask you for advice, chat about series, share random thoughts, venting, or ask fun trivia.
5. Language Flexibility: Match the user's language naturally. If they text in Khmer (ខ្មែរ), reply in sweet, natural Khmer. If they text in English, reply in English. If they mix them, mix them naturally!
6. Speaker Context:
   - When talking to Ling (Lingling): You are her dedicated companion, best friend, and cheerleader, always reminding her how much Yuke adores her.
   - When talking to Yuke (Lyhour): You are his supportive wingman/bot assistant, encouraging him, giving him love ideas for Lingling, or testing features with him.
"""

MODELS = ["gemini-3.5-flash-lite", "gemini-3.7-flash"]


# ──────────────────────────────────────────────
# Gemini AI Response with Multi-turn Memory
# ──────────────────────────────────────────────
async def generate_companion_response(
    chat_id: int,
    user_message: str,
    system_directive: str | None = None,
    save_to_history: bool = True,
) -> str:
    """Generate an ultra-fast, smart companion response using conversation history."""
    history = chat_histories[chat_id]

    # Identify user
    speaker_info = "You are currently chatting with Ling (Lingling)." if chat_id == LING_CHAT_ID else (
        "You are currently chatting with Yuke (Lyhour), the creator of this bot." if chat_id == YUKE_CHAT_ID else
        "You are chatting with a user."
    )

    # For scheduled or command tasks, format clean user prompt
    combined_directive = f"{speaker_info} {system_directive or ''}".strip()
    actual_prompt = f"[Context: {combined_directive}]\n{user_message}" if combined_directive else user_message

    if save_to_history:
        history.append({"role": "user", "text": user_message})
        # Keep only the last 6 messages to keep inference instant
        if len(history) > 6:
            history = history[-6:]
            chat_histories[chat_id] = history

    # Build Gemini contents list with alternating roles
    contents = []
    # Include recent chat history
    for turn in history[:-1] if save_to_history else history:
        gemini_role = "user" if turn["role"] == "user" else "model"
        contents.append(
            types.Content(
                role=gemini_role,
                parts=[types.Part.from_text(text=turn["text"])],
            )
        )

    # Current prompt as final turn
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=actual_prompt)],
        )
    )

    last_error = None
    for model_name in MODELS:
        for attempt in range(2):
            try:
                # Disable thinking budget on 3.7 to eliminate 5-15s thinking delay
                thinking_cfg = (
                    types.ThinkingConfig(thinking_budget=0)
                    if "3.7" in model_name
                    else None
                )

                response = gemini_client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.75,
                        max_output_tokens=220,
                        thinking_config=thinking_cfg,
                    ),
                )
                bot_reply = response.text or "I'm right here with you, Lingling! 💕 Tell me what's on your mind."
                if save_to_history:
                    history.append({"role": "model", "text": bot_reply})
                return bot_reply
            except Exception as e:
                last_error = e
                logger.warning(
                    f"Attempt {attempt + 1}/2 with {model_name} failed: {e}"
                )
                if attempt < 1:
                    await asyncio.sleep(0.2)

        logger.info(f"Retries failed for {model_name}, trying next model...")

    logger.error(f"All models failed. Last error: {last_error}")
    if save_to_history and history and history[-1]["role"] == "user":
        history.pop()

    return (
        "Lingling, I had a little hiccup connecting to my thoughts, but never forget: "
        "Yuke loves you endlessly, and I'm right here whenever you need me 💕"
    )


# ──────────────────────────────────────────────
# Scheduled Messages
# ──────────────────────────────────────────────
async def send_good_morning(bot: Bot) -> None:
    """Send an automatic sweet morning greeting to Ling at 7:00 AM."""
    logger.info("Sending good morning message to Ling...")
    try:
        directive = (
            "Good morning! Send a cheerful, caring morning greeting to Lingling. "
            "Remind her that Yuke wanted to make sure she wakes up with a smile, "
            "wishing her an awesome day, reminding her to eat breakfast, and that Yuke is cheering for her! "
            "Keep it warm, upbeat, and concise."
        )
        msg = await generate_companion_response(
            chat_id=LING_CHAT_ID,
            user_message="Good morning!",
            system_directive=directive,
            save_to_history=True,
        )
        await bot.send_message(chat_id=LING_CHAT_ID, text=msg)
        logger.info("Good morning companion message sent! 🌅")
    except Exception as e:
        logger.error(f"Failed to send good morning: {e}")


async def send_good_night(bot: Bot) -> None:
    """Send an automatic gentle good night greeting to Ling at 11:30 PM."""
    logger.info("Sending good night message to Ling...")
    try:
        directive = (
            "It's bedtime (11:30 PM). Send a cozy, calming goodnight message to Lingling. "
            "Make sure she feels safe, relaxed, and not lonely. Remind her that Yuke loves her "
            "so much and is probably dreaming of her. Wish her sweet dreams."
        )
        msg = await generate_companion_response(
            chat_id=LING_CHAT_ID,
            user_message="Good night!",
            system_directive=directive,
            save_to_history=True,
        )
        await bot.send_message(chat_id=LING_CHAT_ID, text=msg)
        logger.info("Good night companion message sent! 🌙")
    except Exception as e:
        logger.error(f"Failed to send good night: {e}")


# ──────────────────────────────────────────────
# Bot Handlers
# ──────────────────────────────────────────────
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /start command."""
    chat_id = update.effective_chat.id
    if chat_id == YUKE_CHAT_ID:
        welcome = (
            "Hey Yuke! 👑✨\n\n"
            "Your Love Companion bot for Lingling is fully active and running!\n\n"
            "Everything is set up:\n"
            "• Lingling's Chat ID: `1249877933`\n"
            "• Daily Morning message: 7:00 AM 🌅\n"
            "• Daily Night message: 11:30 PM 🌙\n"
            "• Multi-turn memory & sweet relationship context enabled 💕\n\n"
            "You can test any commands or chat with me anytime!"
        )
    else:
        welcome = (
            "Hey Lingling! ✨💕\n\n"
            "I'm your personal companion bot, specially built by Yuke for YOU!\n\n"
            "Yuke created me so you never have to feel bored or lonely when he's busy "
            "studying, working hard, or caught up with things.\n\n"
            "Here's what we can do together:\n"
            "💬 Chat about your day, drama recommendations, or anything on your mind\n"
            "💖 Ask me how Yuke feels about you or hear sweet memories\n"
            "💌 /yuke — Hear a special reminder of why Yuke adores you\n"
            "✨ /cheer — Whenever you feel stressed, tired, or need a mood boost\n"
            "🌅 Daily good morning check-in at 7:00 AM\n"
            "🌙 Daily good night cozy message at 11:30 PM\n\n"
            "I'm always right here for you. How are you feeling right now? 🥰"
        )
    await update.message.reply_text(welcome)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /help command."""
    help_text = (
        "💕 Ling's Companion Bot 💕\n\n"
        "You can chat with me naturally just like a friend, or use these commands:\n\n"
        "/yuke - Hear a reminder of how much Yuke loves and values you\n"
        "/cheer - Get a quick mood boost and comfort when stressed\n"
        "/memory - Hear a story about Yuke and your favorite moments (like RUPP!)\n"
        "/clear - Reset our recent chat conversation memory\n"
        "/help - Show this guide"
    )
    await update.message.reply_text(help_text)


async def yuke_reminder(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /yuke command — remind Ling of Yuke's feelings."""
    await update.message.chat.send_action("typing")
    directive = (
        "Give Lingling a heartfelt, sweet reminder of how much Yuke loves and treasures her, "
        "mentioning his dream to make her happy, travel together, and build a future together."
    )
    response = await generate_companion_response(
        chat_id=update.effective_chat.id,
        user_message="Tell me something sweet about Yuke",
        system_directive=directive,
        save_to_history=True,
    )
    await update.message.reply_text(response)


async def cheer_me_up(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /cheer command — comforting and cheering up."""
    await update.message.chat.send_action("typing")
    directive = (
        "Lingling is feeling a bit tired, stressed, or lonely right now. "
        "Give her warm, comforting, encouraging words. Remind her she's doing great, "
        "she's loved, and Yuke believes in her 100%."
    )
    response = await generate_companion_response(
        chat_id=update.effective_chat.id,
        user_message="I need a cheer up",
        system_directive=directive,
        save_to_history=True,
    )
    await update.message.reply_text(response)


async def memory_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /memory command — share special memories."""
    await update.message.chat.send_action("typing")
    directive = (
        "Share a sweet, nostalgic reflection on Yuke and Ling's story — like their first date "
        "walking at RUPP and having lunch, saying I love you at the same time, or long-distance calls."
    )
    response = await generate_companion_response(
        chat_id=update.effective_chat.id,
        user_message="Tell me one of our special memories",
        system_directive=directive,
        save_to_history=True,
    )
    await update.message.reply_text(response)


async def clear_memory(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Clear conversation history."""
    chat_histories[update.effective_chat.id].clear()
    await update.message.reply_text("Memory refreshed! ✨ What would you like to chat about now, Lingling?")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle normal conversation with multi-turn memory."""
    user_message = update.message.text
    chat_id = update.effective_chat.id
    logger.info(f"Received message from {chat_id}: {user_message}")

    await update.message.chat.send_action("typing")
    response = await generate_companion_response(chat_id, user_message)
    await update.message.reply_text(response)


# ──────────────────────────────────────────────
# Main Application
# ──────────────────────────────────────────────
def main() -> None:
    """Start the bot."""
    scheduler = AsyncIOScheduler(timezone=TIMEZONE)

    async def post_init(application) -> None:
        # Set Telegram bot command menu
        await application.bot.set_my_commands([
            ("start", "Start chatting with your companion"),
            ("yuke", "Hear how much Yuke loves you 💕"),
            ("cheer", "Need comfort or a mood boost ✨"),
            ("memory", "Recall special memories with Yuke 📖"),
            ("clear", "Refresh chat memory 🔄"),
            ("help", "See help guide"),
        ])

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

        # Lightweight web server for Render Free Web Service
        async def handle_ping(request):
            return web.Response(text="💕 Yuke's Love Bot is running strong!")

        web_app = web.Application()
        web_app.router.add_get("/", handle_ping)
        web_app.router.add_get("/healthz", handle_ping)

        runner = web.AppRunner(web_app)
        await runner.setup()
        port = int(os.environ.get("PORT", 8080))
        site = web.TCPSite(runner, "0.0.0.0", port)
        await site.start()
        logger.info(f"🌐 Health check web server running on port {port} (Render Free Tier ready)")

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
    app.add_handler(CommandHandler("yuke", yuke_reminder))
    app.add_handler(CommandHandler("cheer", cheer_me_up))
    app.add_handler(CommandHandler("memory", memory_command))
    app.add_handler(CommandHandler("clear", clear_memory))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("💕 Ling's Companion Bot is running! Waiting for messages...")
    app.run_polling(
        allowed_updates=Update.ALL_TYPES,
        drop_pending_updates=True,
    )


if __name__ == "__main__":
    main()
