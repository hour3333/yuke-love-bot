"""
💕 Yuke's Love Companion for Ling 💕
An intelligent, caring companion bot created by Yuke specifically
for his girlfriend Ling (Lingling).

Main Telegram bot application handling commands, messages, media,
scheduled milestones, and health check web server.
Enforces strict user identity based on Telegram user_id.
"""

import re
import uuid
import asyncio
import logging
from datetime import date, datetime, timedelta
from functools import wraps
from html import escape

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
from google.genai import types

from config import (
    TELEGRAM_BOT_TOKEN,
    GEMINI_API_KEY,
    DATABASE_URL,
    PORT,
    TIMEZONE,
    OWNER_USER_ID,
    GIRLFRIEND_USER_ID,
    LING_CHAT_ID,
    YUKE_CHAT_ID,
    AUTHORIZED_USER_IDS,
    AUTHORIZED_CHAT_IDS,
    get_user_role,
    get_system_prompt_for_role,
    RELATIONSHIP_START_YEAR,
    RELATIONSHIP_START_MONTH,
    RELATIONSHIP_START_DAY,
    PDF_PATTERNS,
    HOW_IS_LING_PATTERNS,
    RELAY_TO_LING_PATTERNS,
    RELAY_TO_YUKE_PATTERNS,
)
from database import (
    init_db,
    db_add_reminder,
    db_get_pending_reminders,
    db_mark_reminder_sent,
    db_clear_user_history,
    db_get_facts,
    db_get_mood_summary,
    db_record_user,
)
from ai_service import (
    chat_histories,
    get_chat_history,
    generate_gemini_response,
    generate_companion_response,
    validate_and_sanitize_response,
    detect_and_report_ling_distress,
    extract_and_save_facts,
    create_and_send_pdf,
    is_query_about_ling,
    answer_yuke_query_about_ling,
    analyze_ling_message_holistically,
    _RATE_LIMIT_WINDOW,
)

# ──────────────────────────────────────────────
# Logging Setup
# ──────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Access Control Decorator
# ──────────────────────────────────────────────
def authorized_only(handler):
    """
    Ensure only authorized users (Owner & Girlfriend) can use this private bot.
    Strictly verifies incoming update.effective_user.id against registered user IDs.
    Unknown users receive a polite rejection without disclosing private details.
    """
    @wraps(handler)
    async def wrapped(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        if user is None or get_user_role(user.id) == "unknown":
            message = update.effective_message
            if message is not None:
                await message.reply_text("Sorry, this is a private bot. ❤️")
            return
        await handler(update, context)

    return wrapped


# ──────────────────────────────────────────────
# Setup & Identity Inspection Command
# (Open to all so owner/girlfriend can find their ID during setup)
# ──────────────────────────────────────────────
async def whoami_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show the user's Telegram user ID and detected role for setup/debugging."""
    user = update.effective_user
    if not user or not update.effective_message:
        return

    user_id = user.id
    role = get_user_role(user_id)
    response = (
        f"Your Telegram ID: {user_id}\n"
        f"Detected role: {role.upper()}"
    )
    await update.effective_message.reply_text(response)


async def my_id_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show detailed Telegram user ID and detected role."""
    user = update.effective_user
    if not user or not update.effective_message:
        return

    user_id = user.id
    role = get_user_role(user_id)

    response = (
        f"🆔 <b>Your Telegram User ID:</b> <code>{user_id}</code>\n"
        f"👤 <b>Detected Role:</b> <code>{role.upper()}</code>\n\n"
    )
    if role in ("yuke", "owner"):
        response += "👑 You are recognized as <b>Yuke</b> (Owner)."
    elif role in ("lingling", "girlfriend"):
        response += "👑 You are recognized as <b>Lingling</b> (Girlfriend)."
    else:
        response += "🔒 You are currently <b>unrecognized</b> (unknown user).\nTo gain access, configure your User ID in the bot environment."

    await update.effective_message.reply_text(response, parse_mode="HTML")


# ──────────────────────────────────────────────
# Scheduled Jobs & Milestone Checkers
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
            chat_id=GIRLFRIEND_USER_ID,
            user_message="Good morning!",
            system_directive=directive,
            save_to_history=True,
            user_id=GIRLFRIEND_USER_ID,
        )
        await bot.send_message(chat_id=GIRLFRIEND_USER_ID, text=msg)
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
            chat_id=GIRLFRIEND_USER_ID,
            user_message="Good night!",
            system_directive=directive,
            save_to_history=True,
            user_id=GIRLFRIEND_USER_ID,
        )
        await bot.send_message(chat_id=GIRLFRIEND_USER_ID, text=msg)
        logger.info("Good night companion message sent! 🌙")
    except Exception as e:
        logger.error(f"Failed to send good night: {e}")


async def send_daily_affirmation(bot: Bot) -> None:
    """Send a personalised midday affirmation to Ling at 12:00 PM."""
    logger.info("Sending daily affirmation to Ling...")
    try:
        facts = db_get_facts(GIRLFRIEND_USER_ID, limit=10)
        facts_context = ""
        if facts:
            facts_context = f"Things you know about her recently: {'; '.join(facts[:5])}. Use this to make the affirmation feel personal, not generic."
        directive = (
            f"It's noon. Send Lingling one genuinely personalised, heartfelt affirmation or compliment — "
            f"something that would make her smile and feel seen. Make it feel natural, not like a bot announcement. "
            f"Keep it short (2-3 sentences max). Don't start with 'Good afternoon' or anything robotic. "
            f"{facts_context}"
        )
        msg = await generate_companion_response(
            chat_id=GIRLFRIEND_USER_ID,
            user_message="",
            system_directive=directive,
            save_to_history=True,
            user_id=GIRLFRIEND_USER_ID,
        )
        await bot.send_message(chat_id=GIRLFRIEND_USER_ID, text=msg)
        logger.info("Daily affirmation sent to Ling ✨")
    except Exception as e:
        logger.error(f"Failed to send daily affirmation: {e}")


async def send_monthly_anniversary(bot: Bot) -> None:
    """Send a sweet monthly anniversary message on the 19th of every month."""
    logger.info("Sending monthly anniversary message...")
    try:
        start_date = date(RELATIONSHIP_START_YEAR, RELATIONSHIP_START_MONTH, RELATIONSHIP_START_DAY)
        today = date.today()
        months = (today.year - start_date.year) * 12 + (today.month - start_date.month)
        directive = (
            f"Today is the 19th — exactly {months} month{'s' if months != 1 else ''} since Yuke and Ling got together on September 19, 2025! "
            "Send a sweet, warm message celebrating this monthly milestone. "
            "Make it feel special but natural — not too formal. "
            "Remind her how beautiful their journey has been and how proud Yuke is of their love. "
            "Keep it heartfelt and concise."
        )
        msg = await generate_companion_response(
            chat_id=GIRLFRIEND_USER_ID,
            user_message="",
            system_directive=directive,
            save_to_history=True,
            user_id=GIRLFRIEND_USER_ID,
        )
        await bot.send_message(chat_id=GIRLFRIEND_USER_ID, text=msg)
        logger.info(f"Monthly anniversary message sent ({months} months) 💕")
    except Exception as e:
        logger.error(f"Failed to send monthly anniversary: {e}")


async def check_relationship_milestones(bot: Bot) -> None:
    """Check if today is a 50-day milestone and celebrate it."""
    try:
        start_date = date(RELATIONSHIP_START_YEAR, RELATIONSHIP_START_MONTH, RELATIONSHIP_START_DAY)
        today = date.today()
        days_together = (today - start_date).days
        if days_together > 0 and days_together % 50 == 0:
            logger.info(f"🎉 Milestone! {days_together} days together!")
            directive = (
                f"Today is a very special day — Yuke and Ling have been together for exactly {days_together} days! "
                "Send a beautiful, genuine celebration message to Ling. "
                "Make her feel how magical this milestone is. Remind her that every single day with Yuke is a blessing. "
                "Keep it warm and joyful — not too long, but full of heart."
            )
            msg = await generate_companion_response(
                chat_id=GIRLFRIEND_USER_ID,
                user_message="",
                system_directive=directive,
                save_to_history=True,
                user_id=GIRLFRIEND_USER_ID,
            )
            await bot.send_message(chat_id=GIRLFRIEND_USER_ID, text=msg)
            # Also notify Owner
            await bot.send_message(
                chat_id=OWNER_USER_ID,
                text=f"🎉 Bro! You and Ling have been together for {days_together} days today! I already sent her something sweet 💕",
            )
    except Exception as e:
        logger.error(f"Failed to check milestones: {e}")


async def send_ling_birthday(bot: Bot) -> None:
    """Send a magical birthday message to Ling on January 6."""
    logger.info("🎂 Sending Ling's birthday message!")
    try:
        directive = (
            "TODAY IS LING'S BIRTHDAY — January 6! 🎂🎉 "
            "Send her the most beautiful, heartfelt, joyful birthday message. "
            "Make her feel like the most special princess in the world. "
            "Remind her that Yuke loves her so deeply and is so grateful she was born. "
            "Make it emotional but not overdone — genuine and from the heart. "
            "You can be a little extra today — it's her birthday! 🎈"
        )
        msg = await generate_companion_response(
            chat_id=GIRLFRIEND_USER_ID,
            user_message="",
            system_directive=directive,
            save_to_history=True,
            user_id=GIRLFRIEND_USER_ID,
        )
        await bot.send_message(chat_id=GIRLFRIEND_USER_ID, text=msg)
        await bot.send_message(
            chat_id=OWNER_USER_ID,
            text="🎂 Yuke!! Today is Ling's birthday! Go make her feel like the princess she is 💕 I already sent her a message from us 🎉",
        )
        logger.info("Ling's birthday message sent! 🎂")
    except Exception as e:
        logger.error(f"Failed to send Ling's birthday: {e}")


async def send_yuke_birthday(bot: Bot) -> None:
    """Send a birthday message about Yuke to Ling on December 23."""
    logger.info("🎂 Yuke's birthday! Notifying Ling...")
    try:
        directive = (
            "TODAY IS YUKE'S BIRTHDAY — December 23! 🎂🎉 "
            "Send Ling a sweet message reminding her it's Lyhour's special day. "
            "Encourage her to do something sweet for him and remind her how lucky he is to have her in his life. "
            "Keep it warm and loving."
        )
        msg = await generate_companion_response(
            chat_id=GIRLFRIEND_USER_ID,
            user_message="",
            system_directive=directive,
            save_to_history=True,
            user_id=GIRLFRIEND_USER_ID,
        )
        await bot.send_message(chat_id=GIRLFRIEND_USER_ID, text=msg)
        logger.info("Yuke's birthday notification sent to Ling! 🎂")
    except Exception as e:
        logger.error(f"Failed to send Yuke birthday notification: {e}")


async def send_weekly_mood_report(bot: Bot) -> None:
    """Send Yuke a weekly mood summary of Ling every Sunday at 9 PM."""
    logger.info("Sending weekly mood report to Yuke...")
    try:
        mood_logs = db_get_mood_summary(GIRLFRIEND_USER_ID, days=7)
        if not mood_logs:
            await bot.send_message(
                chat_id=OWNER_USER_ID,
                text="📊 Weekly Ling Report: She hasn't chatted much this week — might be worth checking in on her! 💕",
            )
            return

        mood_labels = [m["label"] for m in mood_logs]
        avg_score = sum(m["score"] for m in mood_logs) / len(mood_logs)
        mood_summary = ", ".join(mood_labels[-7:])

        prompt = (
            f"You are Yuke's loyal wingman. Here is Ling's mood log from the past 7 days: {mood_summary}. "
            f"Average mood score (1=very sad, 5=very happy): {avg_score:.1f}/5. "
            "Write Yuke a warm, caring 3-4 sentence weekly update like a close friend would. "
            "1. Overall how was Ling's week emotionally? "
            "2. Any patterns you noticed? "
            "3. What's one thing Yuke could do to make next week even better for her?"
        )
        report = await generate_companion_response(
            chat_id=OWNER_USER_ID,
            user_message=prompt,
            save_to_history=False,
            user_id=OWNER_USER_ID,
        )
        await bot.send_message(
            chat_id=OWNER_USER_ID,
            text=f"📊 <b>Ling's Weekly Mood Report</b>\n\n{escape(report)}",
            parse_mode="HTML",
        )
        logger.info("Weekly mood report sent to Yuke ✅")
    except Exception as e:
        logger.error(f"Failed to send weekly mood report: {e}")


# ──────────────────────────────────────────────
# Command Handlers
# ──────────────────────────────────────────────
@authorized_only
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /start command with role-specific views."""
    user = update.effective_user
    role = get_user_role(user.id)

    if role in ("yuke", "owner"):
        welcome = (
            "Hey Yuke! 👑\n\n"
            "Bot is live and private for you and Lingling.\n\n"
            "• Role: Owner (Yuke)\n"
            f"• Ling's User ID: {GIRLFRIEND_USER_ID}\n"
            "• Morning message: 7:00 AM 🌅\n"
            "• Night message: 11:30 PM 🌙\n\n"
            "Owner Commands:\n"
            "/report — Status & mood report on Ling 📊\n"
            "/miss — Send 'I miss you' to Ling 💕\n"
            "/remind — Schedule a reminder for Ling ⏰\n"
            "/memory — Revisit a special memory 📖\n"
            "/website — View anniversary website 🌐\n"
            "/clear — Fresh conversation start 🔄\n"
            "/whoami — Check your Telegram ID & role 🆔\n"
            "/help — Show all commands"
        )
    else:
        welcome = (
            "hey!! 👋\n\n"
            "i'm Miu — Yuke introduced me to you lol\n"
            "basically here to keep you company when he's busy 😊\n\n"
            "Commands:\n"
            "/callyuke — Tell Yuke you want a call 📞\n"
            "/miss — Send 'I miss you' to Yuke 💕\n"
            "/yuke — Hear something sweet about Yuke ❤️\n"
            "/cheer — Need a pick-me-up ✨\n"
            "/pdf — Save notes as PDF 📄\n"
            "/website — View our anniversary website 🌐\n"
            "/clear — Fresh start 🔄\n"
            "/whoami — Check your Telegram ID & role 🆔\n\n"
            "we can talk about literally anything\n"
            "how are you doing rn?"
        )
    await update.effective_message.reply_text(welcome)


@authorized_only
async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /help command with role-appropriate options."""
    role = get_user_role(update.effective_user.id)
    if role in ("yuke", "owner"):
        help_text = (
            "👑 <b>Owner Commands (Yuke):</b>\n\n"
            "/report — Get an update on how Ling is doing 📊\n"
            "/miss — Send 'I miss you' to Ling 💕\n"
            "/website — Open 1-Year Anniversary website 🌐\n"
            "/pdf — Export notes or math solution as PDF 📄\n"
            "/memory — Revisit a special relationship moment 📖\n"
            "/clear — Fresh start for conversation 🔄\n"
            "/whoami — Show your Telegram User ID and role 🆔\n\n"
            "Tip: Text 'tell Ling ...' to relay a message to her!"
        )
    else:
        help_text = (
            "🌸 <b>Ling's Commands:</b>\n\n"
            "/miss — Send 'I miss you' to Yuke 💕\n"
            "/callyuke — Tell Yuke you want a call 📞\n"
            "/yuke — Hear something sweet about Yuke ❤️\n"
            "/cheer — Need comforting or cheering up ✨\n"
            "/pdf — Export notes or study guide as PDF 📄\n"
            "/website — Open our 1-Year Anniversary website 🌐\n"
            "/memory — Revisit a special memory 📖\n"
            "/clear — Fresh start for our chat 🔄\n"
            "/whoami — Show your Telegram User ID and role 🆔\n\n"
            "Tip: Text 'tell Yuke ...' to relay a message to him!"
        )
    await update.effective_message.reply_text(help_text, parse_mode="HTML")


@authorized_only
async def miss_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /miss — sends 'I miss you' to the other partner based on role."""
    role = get_user_role(update.effective_user.id)

    if role in ("yuke", "owner"):
        try:
            await context.bot.send_message(
                chat_id=GIRLFRIEND_USER_ID,
                text="💌 Yuke misses you and wants to know what you're doing rn 🥺",
            )
            await update.effective_message.reply_text("sent to Ling! 💕 she'll see it soon")
            logger.info("Yuke sent miss message to Ling")
        except Exception as e:
            logger.error(f"Failed to send miss to Ling: {e}")
            await update.effective_message.reply_text("oops something went wrong 😅")

    elif role in ("lingling", "girlfriend"):
        try:
            await context.bot.send_message(
                chat_id=OWNER_USER_ID,
                text="💌 Ling misses you and wants to know what you're doing rn 🥺",
            )
            await update.effective_message.reply_text("sent to Yuke 💕 he'll see it!")
            logger.info("Ling sent miss message to Yuke")
        except Exception as e:
            logger.error(f"Failed to send miss to Yuke: {e}")
            await update.effective_message.reply_text("omg something went wrong, try again 😅")
    else:
        await update.effective_message.reply_text("Sorry, this is a private bot. ❤️")


def _parse_remind_args(args: list) -> tuple:
    """Parse '[YYYY-MM-DD] HH:MM text...' (Cambodia time) -> (aware datetime, text). Raises ValueError."""
    now = datetime.now(TIMEZONE)
    if args and re.fullmatch(r"\d{4}-\d{2}-\d{2}", args[0]):
        if len(args) < 3:
            raise ValueError
        day = datetime.strptime(args[0], "%Y-%m-%d")
        hh, mm = map(int, args[1].split(":"))
        when = TIMEZONE.localize(day.replace(hour=hh, minute=mm))
        text = " ".join(args[2:])
    else:
        if len(args) < 2:
            raise ValueError
        hh, mm = map(int, args[0].split(":"))
        when = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if when <= now:
            when += timedelta(days=1)
        text = " ".join(args[1:])
    if when <= now or not text.strip():
        raise ValueError
    return when, text.strip()


async def send_reminder(bot, reminder_id: str, text: str) -> None:
    """Deliver a scheduled reminder to Ling and tell Yuke it went out."""
    try:
        await bot.send_message(chat_id=GIRLFRIEND_USER_ID, text=f"🔔 Reminder from Yuke 💕\n\n{text}")
        db_mark_reminder_sent(reminder_id)
        await bot.send_message(chat_id=OWNER_USER_ID, text=f"✅ Reminder delivered to Ling: {text}")
    except Exception as e:
        logger.error(f"Failed to deliver reminder {reminder_id}: {e}")


@authorized_only
async def remind_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/remind [YYYY-MM-DD] HH:MM text — Yuke schedules a notification to Ling (Cambodia time)."""
    if get_user_role(update.effective_user.id) not in ("yuke", "owner"):
        await update.effective_message.reply_text("Only Yuke can set reminders for Ling 💕")
        return
    try:
        when, text = _parse_remind_args(context.args or [])
    except ValueError:
        await update.effective_message.reply_text(
            "Usage: /remind HH:MM message\nor: /remind YYYY-MM-DD HH:MM message\n(Cambodia time)\n"
            "Example: /remind 18:30 Don't forget to eat dinner 🍜"
        )
        return

    reminder_id = uuid.uuid4().hex
    if not db_add_reminder(reminder_id, text, when.timestamp()):
        await update.effective_message.reply_text("couldn't save the reminder, try again 😅")
        return
    context.application.bot_data["scheduler"].add_job(
        send_reminder, trigger="date", run_date=when,
        args=[context.bot, reminder_id, text], id=f"reminder_{reminder_id}",
    )
    await update.effective_message.reply_text(
        f"⏰ Okay! I'll notify Ling at {when.strftime('%Y-%m-%d %H:%M')} (Cambodia):\n\"{text}\""
    )


@authorized_only
async def call_yuke_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /callyuke — notify Yuke that Ling wants to call (Girlfriend only)."""
    role = get_user_role(update.effective_user.id)
    if role not in ("lingling", "girlfriend"):
        await update.effective_message.reply_text("This command is only for Ling 💕")
        return

    try:
        await context.bot.send_message(
            chat_id=OWNER_USER_ID,
            text="📞 Ling wants to call you rn 💕",
        )
        await update.effective_message.reply_text("sent to Yuke 💕 hopefully he calls you soon")
        logger.info("Ling requested a call from Yuke")
    except Exception as e:
        logger.error(f"Failed to send call request to Yuke: {e}")
        await update.effective_message.reply_text("oops, couldn't send it to Yuke 😅 try again?")


@authorized_only
async def yuke_reminder(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /yuke command — remind Ling of Yuke's feelings."""
    await update.effective_message.chat.send_action("typing")
    directive = (
        "Give Lingling a heartfelt, sweet reminder of how much Yuke loves and treasures her, "
        "mentioning his dream to make her happy, travel together, and build a future together."
    )
    response = await generate_companion_response(
        chat_id=update.effective_chat.id,
        user_message="Tell me something sweet about Yuke",
        system_directive=directive,
        save_to_history=True,
        user_id=update.effective_user.id,
    )
    await update.effective_message.reply_text(response)


@authorized_only
async def cheer_me_up(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /cheer command — comforting and cheering up."""
    await update.effective_message.chat.send_action("typing")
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
        user_id=update.effective_user.id,
    )
    await update.effective_message.reply_text(response)


@authorized_only
async def memory_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /memory command — share special memories."""
    await update.effective_message.chat.send_action("typing")
    directive = (
        "Share a sweet, nostalgic reflection on Yuke and Ling's story — like their first date "
        "walking at RUPP and having lunch, saying I love you at the same time, or long-distance calls."
    )
    response = await generate_companion_response(
        chat_id=update.effective_chat.id,
        user_message="Tell me one of our special memories",
        system_directive=directive,
        save_to_history=True,
        user_id=update.effective_user.id,
    )
    await update.effective_message.reply_text(response)


@authorized_only
async def clear_memory(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /clear command. Clears RAM and records persistent clear point in database."""
    chat_id = update.effective_chat.id
    chat_histories[chat_id].clear()
    db_clear_user_history(chat_id)
    await update.effective_message.reply_text("ok fresh start ✨ (don't worry, i still remember everything in my heart 💕)")


@authorized_only
async def pdf_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/pdf — save the last bot response as a PDF file."""
    chat_id = update.effective_chat.id
    history = get_chat_history(chat_id)

    last_response = None
    for turn in reversed(history):
        if turn["role"] == "model":
            last_response = turn["text"]
            break

    if not last_response:
        await update.effective_message.reply_text("nothing to save yet! chat with me first then use /pdf 😊")
        return

    await update.effective_message.chat.send_action("upload_document")
    try:
        await create_and_send_pdf(
            bot=context.bot,
            chat_id=chat_id,
            title="Notes",
            content=last_response,
            filename="notes.pdf",
        )
    except Exception as e:
        logger.error(f"PDF command failed: {e}")
        await update.effective_message.reply_text("oops couldn't make the pdf 😅 try again?")


@authorized_only
async def ling_report_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/report or /ling — Yuke gets an update on how Ling is feeling (Owner-only)."""
    role = get_user_role(update.effective_user.id)
    if role not in ("yuke", "owner"):
        await update.effective_message.reply_text("This report is only for Yuke 💕")
        return

    await update.effective_message.chat.send_action("typing")
    ling_history = get_chat_history(GIRLFRIEND_USER_ID)
    if not ling_history:
        await update.effective_message.reply_text("Ling hasn't chatted with me yet recently bro! Everything seems quiet.")
        return

    history_text = "\n".join([f"{t['role']}: {t['text']}" for t in ling_history[-8:]])
    prompt = (
        f"You are Yuke's loyal wingman bot. Yuke requested a mood report on his girlfriend Ling.\n"
        f"Here are Ling's recent messages with the bot:\n{history_text}\n\n"
        "Give Yuke a clear, caring 2-3 sentence update like a close bro:\n"
        "1. How her mood seems (happy, chill, stressed, tired, overthinking?)\n"
        "2. What she's been talking about\n"
        "3. Any tip or advice for Yuke on how to support her right now."
    )
    report = await generate_companion_response(
        chat_id=OWNER_USER_ID,
        user_message=prompt,
        save_to_history=False,
        user_id=update.effective_user.id,
    )
    await update.effective_message.reply_text(
        f"📊 <b>Ling Status Report:</b>\n\n{escape(report)}",
        parse_mode="HTML",
    )


@authorized_only
async def website_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /website or /anniversary command — send link to the 1-Year Anniversary website."""
    role = get_user_role(update.effective_user.id)
    if role in ("lingling", "girlfriend"):
        text = (
            "✨ *Our 1-Year Anniversary Website* 💕\n\n"
            "Lyhour made something very special for you, Lingling! "
            "365 days of our love story — from our first date at RUPP to late-night calls, "
            "inside jokes, and memories across all 12 months. ❤️\n\n"
            "🌐 *Open our website here:*\n"
            "https://hour3333.github.io/yukelingling.love/\n\n"
            "Happy 1-Year Anniversary, princess! 🥂✨"
        )
    else:
        text = (
            "✨ *1-Year Anniversary Website* 💕\n\n"
            "Here is the link to you and Ling's website:\n"
            "🌐 https://hour3333.github.io/yukelingling.love/\n\n"
            "Happy 1-Year Anniversary! 365 days of you two together! ❤️"
        )
    await update.effective_message.reply_text(text, parse_mode="Markdown")


# ──────────────────────────────────────────────
# Message & Media Handlers
# ──────────────────────────────────────────────
_pending_bg: dict = {}


async def _flush_background_analysis(user_id: int, chat_id: int, role: str, bot) -> None:
    """Wait briefly for rapid follow-up messages, then analyse them as a single batch."""
    await asyncio.sleep(_RATE_LIMIT_WINDOW)
    texts = _pending_bg.pop(user_id, [])
    if not texts:
        return
    combined = "\n".join(texts)
    try:
        if role in ("lingling", "girlfriend"):
            await analyze_ling_message_holistically(combined, user_id, bot)
        else:
            await extract_and_save_facts(chat_id, combined, user_id=user_id)
    except Exception as e:
        logger.warning(f"Background analysis failed: {e}")


@authorized_only
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle incoming text conversation with verified user identity."""
    if not update.effective_message or not update.effective_message.text:
        return

    user_id = update.effective_user.id
    role = get_user_role(user_id)
    chat_id = update.effective_chat.id
    message_id = update.effective_message.message_id
    user_message = update.effective_message.text
    user_name = update.effective_user.full_name or update.effective_user.username or ""
    db_record_user(user_id, role, display_name=user_name)
    logger.info(f"Telegram User ID: {user_id} | Detected role: {role.upper()} | Message: {user_message}")

    msg_lower = user_message.lower().strip()

    # ── RELAY FEATURE: Yuke → Lingling ──
    if role in ("yuke", "owner"):
        relay_content = None
        for pattern in RELAY_TO_LING_PATTERNS:
            match = re.search(pattern, msg_lower, re.IGNORECASE)
            if match:
                relay_content = match.group(1).strip().strip('"').strip("'")
                break

        if relay_content:
            await update.effective_message.chat.send_action("typing")
            context.user_data["pending_relay"] = relay_content
            confirm_msg = (
                f"wait, you want me to actually send this to Ling rn?\n\n"
                f"➤ \"{relay_content}\"\n\n"
                f"reply yes to confirm 👀"
            )
            await update.effective_message.reply_text(confirm_msg)
            return

        # Owner confirming relay
        if msg_lower in ("yes", "yep", "yeah", "do it", "send", "send it", "yea", "ok", "okay") \
                and context.user_data.get("pending_relay"):
            relay_content = context.user_data.pop("pending_relay")
            try:
                directive = (
                    f"Yuke wants you to send this message to Ling on his behalf: \"{relay_content}\". "
                    "Deliver it naturally and warmly, like a friend passing on a message from her boyfriend. "
                    "Keep it short and sweet."
                )
                ling_msg = await generate_companion_response(
                    chat_id=GIRLFRIEND_USER_ID,
                    user_message=relay_content,
                    system_directive=directive,
                    save_to_history=True,
                    user_id=GIRLFRIEND_USER_ID,
                )
                await context.bot.send_message(chat_id=GIRLFRIEND_USER_ID, text=ling_msg)
                await update.effective_message.reply_text("sent! 😄 let's see what she says lmao")
                logger.info(f"Relayed Yuke's message to Ling: {relay_content}")
            except Exception as e:
                logger.error(f"Failed to relay Yuke→Ling: {e}")
                await update.effective_message.reply_text("oops something went wrong, try again bro 😅")
            return

        # Owner cancelling relay
        if msg_lower in ("no", "nah", "nope", "cancel", "don't", "dont") \
                and context.user_data.get("pending_relay"):
            context.user_data.pop("pending_relay", None)
            await update.effective_message.reply_text("ok no worries, cancelled 👍")
            return

        # ── Natural Language Memory & Conversation Query about Lingling (No Slash Commands) ──
        if is_query_about_ling(user_message):
            await update.effective_message.chat.send_action("typing")
            answer = await answer_yuke_query_about_ling(user_message, user_id)
            await update.effective_message.reply_text(answer)
            return

        # Check if Owner is asking how Ling is doing (legacy fallback)
        is_asking_ling = any(re.search(pat, msg_lower) for pat in HOW_IS_LING_PATTERNS)
        if is_asking_ling:
            await update.effective_message.chat.send_action("typing")
            ling_history = get_chat_history(GIRLFRIEND_USER_ID)
            if not ling_history:
                await update.effective_message.reply_text("Ling hasn't chatted with me yet recently bro! Everything seems quiet on her end.")
                return
            history_text = "\n".join([f"{t['role']}: {t['text']}" for t in ling_history[-8:]])
            prompt = (
                f"You are Yuke's loyal wingman bot. Yuke is asking how his girlfriend Ling is doing.\n"
                f"Here are Ling's recent messages with the bot:\n{history_text}\n\n"
                "Give Yuke a clear, caring 2-3 sentence update like a close bro:\n"
                "1. How her mood seems (happy, chill, stressed, tired, overthinking?)\n"
                "2. What she's been talking about\n"
                "3. Any tip or advice for Yuke on how to support her right now."
            )
            report = await generate_companion_response(
                chat_id=chat_id,
                user_message=prompt,
                save_to_history=False,
                user_id=user_id,
            )
            await update.effective_message.reply_text(f"📊 {report}")
            return

    # ── RELAY FEATURE: Lingling → Yuke ──
    if role in ("lingling", "girlfriend"):
        relay_content = None
        for pattern in RELAY_TO_YUKE_PATTERNS:
            match = re.search(pattern, msg_lower, re.IGNORECASE)
            if match:
                relay_content = match.group(1).strip().strip('"').strip("'")
                break

        if relay_content:
            await update.effective_message.chat.send_action("typing")
            try:
                await context.bot.send_message(
                    chat_id=OWNER_USER_ID,
                    text=f"💌 Ling says: \"{relay_content}\"",
                )
                await update.effective_message.reply_text("sent to Yuke 💕 he'll see it soon!")
                logger.info(f"Relayed Ling's message to Yuke: {relay_content}")
            except Exception as e:
                logger.error(f"Failed to relay Ling→Yuke: {e}")
                await update.effective_message.reply_text("omg something went wrong, try again 😅")
            return

    # ── PDF REQUEST IN CHAT ──
    is_pdf_request = any(re.search(pat, msg_lower) for pat in PDF_PATTERNS)
    if is_pdf_request:
        await update.effective_message.chat.send_action("upload_document")
        history = get_chat_history(chat_id)

        match_topic = re.search(r"(?:make|send|create|give)\s+(?:me\s+)?(?:a\s+)?pdf\s+(?:of|about|for)\s+(.+)", msg_lower)
        if match_topic and match_topic.group(1).strip() not in ("this", "it", "that", "the last message"):
            topic = match_topic.group(1).strip()
            prompt = f"Write comprehensive, well-structured, clear study notes/solution about: {topic}"
            content = await generate_companion_response(
                chat_id=chat_id,
                user_message=prompt,
                save_to_history=True,
                user_id=user_id,
            )
            title = topic.title()
        else:
            last_response = None
            for turn in reversed(history):
                if turn["role"] == "model":
                    last_response = turn["text"]
                    break
            if not last_response:
                await update.effective_message.reply_text("nothing to make a pdf from yet! ask me something or solve a problem first 😊")
                return
            content = last_response
            title = "Notes & Summary"

        try:
            await create_and_send_pdf(
                bot=context.bot,
                chat_id=chat_id,
                title=title,
                content=content,
                filename="document.pdf",
            )
            return
        except Exception as e:
            logger.error(f"Error creating PDF: {e}")
            await update.effective_message.reply_text("oops couldn't generate the pdf 😅 try again?")
            return

    # ── Normal Conversation ──
    await update.effective_message.chat.send_action("typing")
    response = await generate_companion_response(
        chat_id=chat_id,
        user_message=user_message,
        user_id=user_id,
        message_id=message_id,
    )
    await update.effective_message.reply_text(response)

    # ── Background Tasks: Facts Extraction, Mood Monitoring & Memory Analysis ──
    # Rapid-fire messages are batched: texts arriving within the window are analysed together
    # as one task, so nothing (e.g. a distress message) is dropped.
    _buf = _pending_bg.setdefault(user_id, [])
    _buf.append(user_message)
    if len(_buf) == 1:
        asyncio.create_task(_flush_background_analysis(user_id, chat_id, role, context.bot))


@authorized_only
async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle photo messages with verified user identity."""
    if not update.effective_message or not update.effective_message.photo:
        return

    user_id = update.effective_user.id
    role = get_user_role(user_id)
    caption = update.effective_message.caption or ""
    db_record_user(user_id, role, display_name=update.effective_user.full_name or "")
    logger.info(f"Telegram User ID: {user_id} | Detected role: {role.upper()} | Photo caption: '{caption}'")

    await update.effective_message.chat.send_action("typing")

    try:
        photo = update.effective_message.photo[-1]
        tg_file = await context.bot.get_file(photo.file_id)
        image_bytes = await tg_file.download_as_bytearray()

        if role in ("lingling", "girlfriend"):
            speaker_info = "You are chatting with LINGLING (Ling) — Yuke's girlfriend, the princess. NEVER call her Yuke or bro."
        elif role in ("yuke", "owner"):
            speaker_info = "You are chatting with YUKE (Choun Lyhour) — the creator of this bot, Ling's boyfriend. Call him Yuke or bro. NEVER call him Ling."
        else:
            speaker_info = "You are chatting with an unknown guest. Be polite and general."

        if caption:
            prompt_text = (
                f"[{speaker_info}]\n"
                f"They sent a photo with this caption: \"{caption}\"\n"
                "React to both the photo and caption naturally like a close friend would over text. "
                "Keep it short and casual."
            )
        else:
            prompt_text = (
                f"[{speaker_info}]\n"
                "They sent you a photo with no caption. "
                "React to it naturally like a close friend would — short, casual, curious or funny. "
                "If there's text in the photo, you can read and comment on it."
            )

        contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part.from_bytes(
                        data=bytes(image_bytes),
                        mime_type="image/jpeg",
                    ),
                    types.Part.from_text(text=prompt_text),
                ],
            )
        ]

        try:
            response_text = await generate_gemini_response(
                contents,
                system_instruction=get_system_prompt_for_role(role),
                max_output_tokens=600,
            )
            if not response_text:
                if role in ("yuke", "owner"):
                    response_text = "Got your photo bro! 📸"
                elif role in ("lingling", "girlfriend"):
                    response_text = "omg what is this 😭"
                else:
                    response_text = "Thanks for the photo!"
            response_text = validate_and_sanitize_response(response_text, role)
        except Exception as e:
            logger.error(f"Gemini vision attempt failed: {e}")
            response_text = "omg i can't see the photo properly 😅 try sending it again?"

        history_note = f"[sent a photo{': ' + caption if caption else ''}]"
        history = get_chat_history(user_id)
        history.append({"role": "user", "text": history_note})
        history.append({"role": "model", "text": response_text})

        await update.effective_message.reply_text(response_text)

        if role in ("lingling", "girlfriend") and caption:
            asyncio.create_task(detect_and_report_ling_distress(context.bot, f"[Photo caption: {caption}]"))

    except Exception as e:
        logger.error(f"Error handling photo: {e}")
        await update.effective_message.reply_text("omg something went wrong with the photo 😅")


@authorized_only
async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle incoming voice notes with verified user identity."""
    if not update.effective_message:
        return

    user_id = update.effective_user.id
    role = get_user_role(user_id)
    voice = update.effective_message.voice or update.effective_message.audio
    if not voice:
        return

    db_record_user(user_id, role, display_name=update.effective_user.full_name or "")
    logger.info(f"Telegram User ID: {user_id} | Detected role: {role.upper()} | Voice duration: {getattr(voice, 'duration', 0)}s")
    await update.effective_message.chat.send_action("typing")

    try:
        tg_file = await context.bot.get_file(voice.file_id)
        audio_bytes = await tg_file.download_as_bytearray()
        raw_mime = getattr(voice, "mime_type", "audio/ogg") or "audio/ogg"
        mime_type = raw_mime.split(";")[0].strip() if ";" in raw_mime else raw_mime

        if role in ("lingling", "girlfriend"):
            speaker_info = "You are chatting with LINGLING (Ling) — Yuke's girlfriend, the princess. NEVER call her Yuke or bro."
        elif role in ("yuke", "owner"):
            speaker_info = "You are chatting with YUKE (Choun Lyhour) — the creator of this bot, Ling's boyfriend. Call him Yuke or bro. NEVER call him Ling."
        else:
            speaker_info = "You are chatting with an unknown guest. Be polite and general."

        prompt_text = (
            f"[{speaker_info}]\n"
            "They sent you an audio voice message. "
            "Listen carefully to what they said (understand Khmer, English, or mixed language), "
            "their tone, and emotions. Reply back naturally like a close friend texting them. "
            "Keep your reply natural, warm, and conversational."
        )

        contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part.from_bytes(
                        data=bytes(audio_bytes),
                        mime_type=mime_type,
                    ),
                    types.Part.from_text(text=prompt_text),
                ],
            )
        ]

        try:
            response_text = await generate_gemini_response(
                contents,
                system_instruction=get_system_prompt_for_role(role),
                max_output_tokens=600,
            )
            if not response_text:
                if role in ("yuke", "owner"):
                    response_text = "Got your voice message bro! 🎙️"
                elif role in ("lingling", "girlfriend"):
                    response_text = "i heard your voice message! 💕"
                else:
                    response_text = "I heard your voice message!"
            response_text = validate_and_sanitize_response(response_text, role)
        except Exception as e:
            logger.error(f"Gemini voice processing failed: {e}")
            response_text = "omg i had trouble loading your voice message 😅 could you try sending it again?"

        history = get_chat_history(user_id)
        history.append({"role": "user", "text": "[sent a voice message]"})
        history.append({"role": "model", "text": response_text})

        await update.effective_message.reply_text(response_text)

        if role in ("lingling", "girlfriend"):
            asyncio.create_task(detect_and_report_ling_distress(context.bot, f"[Voice message from Ling: {response_text}]"))

    except Exception as e:
        logger.error(f"Error handling voice message: {e}")
        await update.effective_message.reply_text("oops, couldn't process that voice note 😅")


# ──────────────────────────────────────────────
# Global Error Handler
# ──────────────────────────────────────────────
async def global_error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Log errors caused by updates and gracefully inform user."""
    logger.error(f"Exception while handling an update: {context.error}", exc_info=context.error)
    if isinstance(update, Update) and update.effective_message:
        try:
            await update.effective_message.reply_text(
                "sorry, i had a little trouble just now 😅 please try texting me again!"
            )
        except Exception:
            pass


# ──────────────────────────────────────────────
# Application Initialization & Entry Point
# ──────────────────────────────────────────────
def main() -> None:
    """Initialize database, scheduler, web server, and start Telegram bot."""
    if not TELEGRAM_BOT_TOKEN:
        raise ValueError("Please set TELEGRAM_BOT_TOKEN environment variable")
    if not GEMINI_API_KEY:
        raise ValueError("Please set GEMINI_API_KEY environment variable")

    # Initialize Database
    init_db()

    # Async Scheduler for Daily & Monthly Companion Milestones
    scheduler = AsyncIOScheduler(timezone=TIMEZONE)

    async def post_init(application) -> None:
        # Register Bot Commands Menu in Telegram UI
        await application.bot.set_my_commands([
            ("start",       "Start chatting"),
            ("miss",        "Send 'I miss you' to the other person 💕"),
            ("callyuke",    "Tell Yuke you want a call 📞 (Ling only)"),
            ("report",      "Get a mood report on Ling 📊 (Yuke only)"),
            ("remind",      "Schedule a reminder for Ling ⏰ (Yuke only)"),
            ("pdf",         "Export notes or solution as PDF 📄"),
            ("yuke",        "Hear something sweet about Yuke"),
            ("cheer",       "Need a pick-me-up ✨"),
            ("memory",      "Revisit a special moment 📖"),
            ("website",     "Our 1-Year Anniversary Website 🌐"),
            ("clear",       "Fresh start 🔄"),
            ("whoami",      "Check your Telegram ID & role 🆔"),
            ("myid",        "Show your Telegram User ID 🆔"),
            ("help",        "Show help"),
        ])

        # Good morning: 7:00 AM Cambodia time
        scheduler.add_job(
            send_good_morning,
            trigger="cron",
            hour=7,
            minute=0,
            args=[application.bot],
            id="good_morning",
            replace_existing=True,
        )

        # Good night: 11:30 PM Cambodia time
        scheduler.add_job(
            send_good_night,
            trigger="cron",
            hour=23,
            minute=30,
            args=[application.bot],
            id="good_night",
            replace_existing=True,
        )

        # Daily affirmation: 12:00 PM Cambodia time
        scheduler.add_job(
            send_daily_affirmation,
            trigger="cron",
            hour=12,
            minute=0,
            args=[application.bot],
            id="daily_affirmation",
            replace_existing=True,
        )

        # Monthly anniversary: 19th of each month (12:00 AM midnight)
        scheduler.add_job(
            send_monthly_anniversary,
            trigger="cron",
            day=19,
            hour=0,
            minute=0,
            args=[application.bot],
            id="monthly_anniversary",
            replace_existing=True,
        )

        # 50-Day relationship milestone checker: 9:00 AM daily
        scheduler.add_job(
            check_relationship_milestones,
            trigger="cron",
            hour=9,
            minute=0,
            args=[application.bot],
            id="milestone_checker",
            replace_existing=True,
        )

        # Ling's birthday: January 6 (12:00 AM midnight)
        scheduler.add_job(
            send_ling_birthday,
            trigger="cron",
            month=1,
            day=6,
            hour=0,
            minute=0,
            args=[application.bot],
            id="ling_birthday",
            replace_existing=True,
        )

        # Yuke's birthday: December 23 (12:00 AM midnight)
        scheduler.add_job(
            send_yuke_birthday,
            trigger="cron",
            month=12,
            day=23,
            hour=0,
            minute=0,
            args=[application.bot],
            id="yuke_birthday",
            replace_existing=True,
        )

        # Weekly mood report: Sunday 9:00 PM
        scheduler.add_job(
            send_weekly_mood_report,
            trigger="cron",
            day_of_week="sun",
            hour=21,
            minute=0,
            args=[application.bot],
            id="weekly_mood_report",
            replace_existing=True,
        )

        application.bot_data["scheduler"] = scheduler

        # Re-schedule reminders that were saved before a restart (overdue ones go out shortly)
        for r in db_get_pending_reminders():
            run_at = max(datetime.fromtimestamp(r["remind_at"], TIMEZONE), datetime.now(TIMEZONE) + timedelta(seconds=5))
            scheduler.add_job(
                send_reminder, trigger="date", run_date=run_at,
                args=[application.bot, r["id"], r["text"]], id=f"reminder_{r['id']}",
                replace_existing=True,
            )

        scheduler.start()
        logger.info(
            "⏰ Scheduler running:\n"
            "  🌅 Good morning: 7:00 AM\n"
            "  ✨ Daily affirmation: 12:00 PM\n"
            "  🌙 Good night: 11:30 PM\n"
            "  💕 Monthly anniversary: 19th of each month (12:00 AM)\n"
            "  🎉 Milestone checker: daily at 9:00 AM\n"
            "  🎂 Ling birthday: Jan 6 | Yuke birthday: Dec 23\n"
            "  📊 Weekly mood report: Sunday 9:00 PM\n"
            "  (All times: Phnom Penh, UTC+7)"
        )

        # Health check web server for Render Web Service Free Tier
        async def handle_ping(request):
            return web.Response(text="💕 Yuke's Love Bot is running strong!")

        web_app = web.Application()
        web_app.router.add_get("/", handle_ping)
        web_app.router.add_get("/healthz", handle_ping)

        runner = web.AppRunner(web_app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", PORT)
        await site.start()
        logger.info(f"🌐 Health check web server running on port {PORT} (Render Free Tier ready)")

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

    # Setup & Debugging commands (accessible by anyone so IDs can be discovered)
    app.add_handler(CommandHandler("whoami", whoami_command))
    app.add_handler(CommandHandler("myid", my_id_command))

    # Register authenticated commands
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("miss", miss_command))
    app.add_handler(CommandHandler("callyuke", call_yuke_command))
    app.add_handler(CommandHandler("report", ling_report_command))
    app.add_handler(CommandHandler("ling", ling_report_command))
    app.add_handler(CommandHandler("remind", remind_command))
    app.add_handler(CommandHandler("pdf", pdf_command))
    app.add_handler(CommandHandler("yuke", yuke_reminder))
    app.add_handler(CommandHandler("cheer", cheer_me_up))
    app.add_handler(CommandHandler("memory", memory_command))
    app.add_handler(CommandHandler("website", website_command))
    app.add_handler(CommandHandler("anniversary", website_command))
    app.add_handler(CommandHandler("clear", clear_memory))

    # Messages and media
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_voice))

    # Global error handler
    app.add_error_handler(global_error_handler)

    logger.info("💕 Ling's Companion Bot is initialized and running! Waiting for updates...")
    app.run_polling(
        allowed_updates=Update.ALL_TYPES,
        drop_pending_updates=True,
    )


if __name__ == "__main__":
    main()
