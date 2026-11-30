"""
💕 Yuke's Love Companion for Ling 💕
An intelligent, caring companion bot created by Yuke specifically
for his girlfriend Ling (Lingling).

Main Telegram bot application handling commands, messages, media,
scheduled milestones, and health check web server.
Enforces strict user identity based on Telegram user_id.
"""

import re
import random
import time
import uuid
import asyncio
import logging
from contextlib import asynccontextmanager, suppress
from datetime import date, datetime, timedelta
from functools import wraps
from html import escape

from telegram import Update, Bot
from telegram.error import Conflict
from telegram.ext import (
    ApplicationBuilder,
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
    GEMINI_MODEL,
    DROP_PENDING_UPDATES,
    PORT,
    TIMEZONE,
    CHECKIN_START_HOUR,
    CHECKIN_END_HOUR,
    CHECKIN_MIN_GAP_MINUTES,
    CHECKIN_MAX_GAP_MINUTES,
    CHECKIN_RECENT_ACTIVITY_MINUTES,
    CHECKIN_MAX_UNANSWERED,
    CHECKIN_POLL_MINUTES,
    LING_PERIOD_CARE_HINT,
    is_ling_period_window,
    OWNER_USER_ID,
    GIRLFRIEND_USER_ID,
    AUTHORIZED_USER_IDS,
    get_user_role,
    get_system_prompt_for_role,
    PDF_PATTERNS,
    HOW_IS_LING_PATTERNS,
    RELAY_TO_LING_PATTERNS,
    RELAY_TO_YUKE_PATTERNS,
)
from database import (
    DatabaseOperationError,
    DatabaseInitializationError,
    is_postgres,
    init_db,
    db_add_reminder,
    db_get_pending_reminders,
    db_mark_reminder_sent,
    db_clear_user_history,
    db_get_cleared_at,
    db_get_recent_messages_with_dates,
    db_get_facts,
    db_get_long_term_memories,
    db_get_mood_summary,
    db_record_user,
    db_save_message,
)
from ai_service import (
    RequestClearedError,
    get_chat_history_async,
    build_memory_context,
    invalidate_chat_history,
    generate_gemini_response,
    generate_companion_response,
    validate_and_sanitize_response,
    detect_and_report_ling_distress,
    extract_and_save_facts,
    create_and_send_pdf,
    is_query_about_ling,
    answer_yuke_query_about_ling,
    analyze_ling_message_holistically,
    consolidate_older_conversation,
    migrate_legacy_memories,
    embed_and_save_message_async,
    get_last_successful_gemini_model,
    spawn_background,
    _user_last_msg_time,
    _RATE_LIMIT_WINDOW,
)

# ──────────────────────────────────────────────
# Logging Setup
# ──────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
# HTTPX request logs include full request URLs; Telegram Bot API URLs contain
# the bot token in the path. Keep routine transport logs out of application logs.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)
_PROCESS_STARTED_AT = time.monotonic()
_LAST_TELEGRAM_CONFLICT_AT = None
_LAST_TELEGRAM_CONFLICT_LOG_AT = 0.0
_POLLING_CONFLICT_GRACE_SECONDS = 120.0


# ──────────────────────────────────────────────
# Access Control and Privacy Boundary
# ──────────────────────────────────────────────
PRIVATE_CHAT_ONLY_MESSAGE = "For privacy, this feature is only available in a private chat with the bot."


def can_access_private_data(update: Update) -> bool:
    """Return whether an update is from an authorized user in a private chat."""
    user = update.effective_user
    chat = update.effective_chat
    return bool(
        user is not None
        and chat is not None
        and chat.type == "private"
        and user.id in AUTHORIZED_USER_IDS
    )


async def _reply_privacy_denial(update: Update) -> None:
    message = update.effective_message
    if message is None:
        return
    text = (
        PRIVATE_CHAT_ONLY_MESSAGE
        if update.effective_chat is None or update.effective_chat.type != "private"
        else "Sorry, this is a private bot. ❤️"
    )
    try:
        await message.reply_text(text)
    except Exception as exc:
        logger.warning("privacy_denial_reply_failed exception_type=%s", type(exc).__name__)


# Updates are processed concurrently (see ApplicationBuilder.concurrent_updates),
# so one slow AI reply for one person never blocks the other person's chat.
# This per-user lock keeps each person's own messages in order.
# Only authorized users reach it, so the dict stays tiny.
_user_update_locks: dict[int, asyncio.Lock] = {}


def user_update_lock(user_id: int) -> asyncio.Lock:
    """Return the lock that serializes one user's updates and history writes."""
    lock = _user_update_locks.get(user_id)
    if lock is None:
        lock = _user_update_locks[user_id] = asyncio.Lock()
    return lock


def private_authorized_only(handler):
    """
    Require both an authorized Telegram user ID and a private chat.
    Runs the handler under that user's lock so their updates stay in order.
    """
    @wraps(handler)
    async def wrapped(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not can_access_private_data(update):
            await _reply_privacy_denial(update)
            return
        async with user_update_lock(update.effective_user.id):
            await handler(update, context)

    return wrapped


async def reject_non_private_chat(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Reject group, supergroup, and channel messages before other handlers run."""
    await _reply_privacy_denial(update)


# ──────────────────────────────────────────────
# Telegram Delivery Helpers
# ──────────────────────────────────────────────
# Telegram rejects text over 4096 UTF-16 code units; keep some headroom.
TELEGRAM_TEXT_LIMIT = 4000
# Telegram shows a chat action for about 5 seconds, so refresh it a little sooner.
_CHAT_ACTION_REFRESH_SECONDS = 4.0


def _utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def split_for_telegram(text: str, limit: int = TELEGRAM_TEXT_LIMIT) -> list[str]:
    """Split text into Telegram-sized chunks, preferring paragraph, line, then word breaks."""
    remaining = (text or "").strip()
    chunks: list[str] = []
    while _utf16_len(remaining) > limit:
        # Longest prefix that fits, measured the way Telegram counts length.
        lo, hi = 1, len(remaining)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if _utf16_len(remaining[:mid]) <= limit:
                lo = mid
            else:
                hi = mid - 1
        window = remaining[:lo]
        cut = lo
        for separator in ("\n\n", "\n", " "):
            index = window.rfind(separator)
            if index > lo // 2:  # avoid leaving a tiny fragment behind
                cut = index
                break
        chunks.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    if remaining or not chunks:
        chunks.append(remaining)
    return chunks


async def reply_text_in_chunks(message, text: str) -> None:
    """Reply with plain text, splitting it if it exceeds Telegram's message limit."""
    for chunk in split_for_telegram(text):
        await message.reply_text(chunk)


async def send_text_in_chunks(bot: Bot, chat_id: int, text: str) -> None:
    """Send plain text, splitting it if it exceeds Telegram's message limit."""
    for chunk in split_for_telegram(text):
        await bot.send_message(chat_id=chat_id, text=chunk)


@asynccontextmanager
async def keep_chat_action(chat, action: str = "typing"):
    """Show a chat action (e.g. "typing…") and keep it visible until the block finishes."""

    async def _send() -> None:
        try:
            await chat.send_action(action)
        except Exception as exc:
            logger.debug("chat_action_failed action=%s exception_type=%s", action, type(exc).__name__)

    async def _refresh() -> None:
        while True:
            await asyncio.sleep(_CHAT_ACTION_REFRESH_SECONDS)
            await _send()

    await _send()
    refresher = asyncio.create_task(_refresh())
    try:
        yield
    finally:
        refresher.cancel()
        with suppress(asyncio.CancelledError):
            await refresher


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
async def _ling_clear_cutoff_matches(expected_cutoff: float) -> bool:
    """Check that Ling's memory has not been cleared since a task began."""
    return await asyncio.to_thread(db_get_cleared_at, GIRLFRIEND_USER_ID) == expected_cutoff


SCHEDULED_GENERATION_ATTEMPTS = 3
SCHEDULED_RETRY_DELAY_SECONDS = 60.0
# If the machine was asleep or busy at a job's scheduled time, still run it
# when it is at most this late (APScheduler's default is only 1 second).
SCHEDULER_MISFIRE_GRACE_SECONDS = 3600


async def _generate_scheduled_message(bot: Bot, description: str, **kwargs) -> str | None:
    """
    Generate a scheduled message, retrying transient AI failures.

    Unprompted messages must never be the "I had a hiccup" fallback text, so
    after the final failed attempt this returns None and privately tells the
    owner the message was skipped.
    """
    for attempt in range(1, SCHEDULED_GENERATION_ATTEMPTS + 1):
        try:
            return await generate_companion_response(raise_on_failure=True, **kwargs)
        except (DatabaseOperationError, RequestClearedError):
            raise
        except Exception as exc:
            logger.warning(
                "scheduled_generation_attempt_failed description=%s attempt=%s exception_type=%s",
                description,
                attempt,
                type(exc).__name__,
            )
            if attempt < SCHEDULED_GENERATION_ATTEMPTS:
                await asyncio.sleep(SCHEDULED_RETRY_DELAY_SECONDS * attempt)

    logger.error("scheduled_message_skipped description=%s reason=ai_unavailable", description)
    try:
        await bot.send_message(
            chat_id=OWNER_USER_ID,
            text=(
                f"⚠️ I skipped today's {description} because the AI service kept failing "
                f"after {SCHEDULED_GENERATION_ATTEMPTS} tries."
            ),
        )
    except Exception as exc:
        logger.warning("scheduled_skip_notice_failed exception_type=%s", type(exc).__name__)
    return None


async def send_good_morning(bot: Bot) -> None:
    """Send an automatic sweet morning greeting to Ling at 7:00 AM."""
    logger.info("Sending good morning message to Ling...")
    try:
        clear_cutoff = await asyncio.to_thread(db_get_cleared_at, GIRLFRIEND_USER_ID)
        directive = (
            "Good morning! Send a cheerful, caring morning greeting to Lingling. "
            "Remind her that Yuke wanted to make sure she wakes up with a smile, "
            "wishing her an awesome day, reminding her to eat breakfast, and that Yuke is cheering for her! "
            "Keep it warm, upbeat, and concise."
        )
        msg = await _generate_scheduled_message(
            bot,
            "good morning message for Ling",
            chat_id=GIRLFRIEND_USER_ID,
            # Empty: Ling did not send anything, so nothing is saved as her message.
            user_message="",
            system_directive=directive,
            save_to_history=True,
            user_id=GIRLFRIEND_USER_ID,
            created_at=time.time(),
            clear_cutoffs={GIRLFRIEND_USER_ID: clear_cutoff},
        )
        if msg is None or not await _ling_clear_cutoff_matches(clear_cutoff):
            return
        await send_text_in_chunks(bot, GIRLFRIEND_USER_ID, msg)
        logger.info("Good morning companion message sent! 🌅")
    except Exception as e:
        logger.error("scheduled_message_failed operation=good_morning exception_type=%s", type(e).__name__)


async def send_good_night(bot: Bot) -> None:
    """Send an automatic gentle good night greeting to Ling at 11:30 PM."""
    logger.info("Sending good night message to Ling...")
    try:
        clear_cutoff = await asyncio.to_thread(db_get_cleared_at, GIRLFRIEND_USER_ID)
        directive = (
            "It's bedtime (11:30 PM). Send a cozy, calming goodnight message to Lingling. "
            "Make sure she feels safe, relaxed, and not lonely. Remind her that Yuke loves her "
            "so much and is probably dreaming of her. Wish her sweet dreams."
        )
        msg = await _generate_scheduled_message(
            bot,
            "good night message for Ling",
            chat_id=GIRLFRIEND_USER_ID,
            # Empty: Ling did not send anything, so nothing is saved as her message.
            user_message="",
            system_directive=directive,
            save_to_history=True,
            user_id=GIRLFRIEND_USER_ID,
            created_at=time.time(),
            clear_cutoffs={GIRLFRIEND_USER_ID: clear_cutoff},
        )
        if msg is None or not await _ling_clear_cutoff_matches(clear_cutoff):
            return
        await send_text_in_chunks(bot, GIRLFRIEND_USER_ID, msg)
        logger.info("Good night companion message sent! 🌙")
    except Exception as e:
        logger.error("scheduled_message_failed operation=good_night exception_type=%s", type(e).__name__)


async def send_daily_affirmation(bot: Bot) -> None:
    """Send a personalised midday affirmation to Ling at 12:00 PM."""
    logger.info("Sending daily affirmation to Ling...")
    try:
        clear_cutoff = await asyncio.to_thread(db_get_cleared_at, GIRLFRIEND_USER_ID)
        memories = await asyncio.to_thread(db_get_long_term_memories, GIRLFRIEND_USER_ID, limit=10)
        facts = [str(m.get("content") or "") for m in memories if m.get("content")]
        facts_context = ""
        if facts:
            facts_context = f"Things you know about her recently: {'; '.join(facts[:5])}. Use this to make the affirmation feel personal, not generic."
        directive = (
            f"It's noon. Send Lingling one genuinely personalised, heartfelt affirmation or compliment — "
            f"something that would make her smile and feel seen. Make it feel natural, not like a bot announcement. "
            f"Keep it short (2-3 sentences max). Don't start with 'Good afternoon' or anything robotic. "
            f"{facts_context}"
        )
        msg = await _generate_scheduled_message(
            bot,
            "midday affirmation for Ling",
            chat_id=GIRLFRIEND_USER_ID,
            user_message="",
            system_directive=directive,
            save_to_history=True,
            user_id=GIRLFRIEND_USER_ID,
            created_at=time.time(),
            clear_cutoffs={GIRLFRIEND_USER_ID: clear_cutoff},
        )
        if msg is None or not await _ling_clear_cutoff_matches(clear_cutoff):
            return
        await send_text_in_chunks(bot, GIRLFRIEND_USER_ID, msg)
        logger.info("Daily affirmation sent to Ling ✨")
    except Exception as e:
        logger.error("scheduled_message_failed operation=daily_affirmation exception_type=%s", type(e).__name__)


# Pacing state for proactive check-ins (in memory; resets harmlessly on restart).
_checkin_state: dict = {"next_at": None, "sent_at": []}


def _random_checkin_gap_seconds() -> float:
    return random.uniform(CHECKIN_MIN_GAP_MINUTES, CHECKIN_MAX_GAP_MINUTES) * 60


def _checkin_directive(now_local: datetime) -> str:
    directive = (
        "You are texting Ling first — she did not just message you. Send a short, natural check-in, "
        "like a caring friend who was thinking about her. Ask ONE curious question to get to know her "
        "better or follow up on something she told you before (her day, food, feelings, classes, friends, "
        "what she's watching, her dreams). Don't repeat a question you asked recently. "
        "Mentioning Khmer noodles (num banh chok) is fine once in a while, not every time. "
        f"It is {now_local.strftime('%A %H:%M')} in Phnom Penh — fit the time of day. "
        "One or two sentences, no lists."
    )
    if is_ling_period_window(now_local.day):
        directive += " " + LING_PERIOD_CARE_HINT
    return directive


async def maybe_send_ling_checkin(bot: Bot, now: float | None = None) -> bool:
    """
    Poll-driven proactive check-in for Ling. Sends at most one message, every
    60–120 minutes, only during waking hours, never right after she chatted,
    and stays quiet after CHECKIN_MAX_UNANSWERED ignored check-ins.
    Returns True when a check-in was sent.
    """
    now = time.time() if now is None else now
    now_local = datetime.fromtimestamp(now, TIMEZONE)
    if not (CHECKIN_START_HOUR <= now_local.hour < CHECKIN_END_HOUR):
        return False
    try:
        recent = await asyncio.to_thread(db_get_recent_messages_with_dates, GIRLFRIEND_USER_ID, 20)
        last_user_at = max((float(m["created_at"]) for m in recent if m.get("role") == "user"), default=0.0)
        last_any_at = max((float(m["created_at"]) for m in recent), default=0.0)

        # She is actively chatting: no need to poke her, push the next check-in out.
        if now - last_user_at < CHECKIN_RECENT_ACTIVITY_MINUTES * 60:
            _checkin_state["next_at"] = now + _random_checkin_gap_seconds()
            return False

        sent_at = [t for t in _checkin_state["sent_at"] if t > last_user_at]
        _checkin_state["sent_at"] = sent_at
        if len(sent_at) >= CHECKIN_MAX_UNANSWERED:
            return False

        if _checkin_state["next_at"] is None:
            _checkin_state["next_at"] = max(last_any_at, now - CHECKIN_MAX_GAP_MINUTES * 60) + _random_checkin_gap_seconds()
        if now < _checkin_state["next_at"]:
            return False

        clear_cutoff = await asyncio.to_thread(db_get_cleared_at, GIRLFRIEND_USER_ID)
        msg = await _generate_scheduled_message(
            bot,
            "check-in message for Ling",
            chat_id=GIRLFRIEND_USER_ID,
            user_message="",
            system_directive=_checkin_directive(now_local),
            save_to_history=True,
            user_id=GIRLFRIEND_USER_ID,
            created_at=now,
            clear_cutoffs={GIRLFRIEND_USER_ID: clear_cutoff},
        )
        _checkin_state["next_at"] = now + _random_checkin_gap_seconds()
        if msg is None or not await _ling_clear_cutoff_matches(clear_cutoff):
            return False
        await send_text_in_chunks(bot, GIRLFRIEND_USER_ID, msg)
        _checkin_state["sent_at"].append(now)
        logger.info("scheduled_message_sent operation=ling_checkin")
        return True
    except Exception as e:
        logger.error("scheduled_message_failed operation=ling_checkin exception_type=%s", type(e).__name__)
        return False


async def send_weekly_mood_report(bot: Bot) -> None:
    """Send Yuke a weekly mood summary of Ling every Sunday at 9 PM."""
    logger.info("Sending weekly mood report to Yuke...")
    try:
        clear_cutoff = await asyncio.to_thread(db_get_cleared_at, GIRLFRIEND_USER_ID)
        mood_logs = await asyncio.to_thread(db_get_mood_summary, GIRLFRIEND_USER_ID, days=7)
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
        report = await _generate_scheduled_message(
            bot,
            "weekly mood report",
            chat_id=OWNER_USER_ID,
            user_message=prompt,
            save_to_history=False,
            user_id=OWNER_USER_ID,
            clear_cutoffs={GIRLFRIEND_USER_ID: clear_cutoff},
        )
        if report is None or not await _ling_clear_cutoff_matches(clear_cutoff):
            return
        await bot.send_message(
            chat_id=OWNER_USER_ID,
            text=f"📊 <b>Ling's Weekly Mood Report</b>\n\n{escape(report[:TELEGRAM_TEXT_LIMIT - 200])}",
            parse_mode="HTML",
        )
        logger.info("Weekly mood report sent to Yuke ✅")
    except Exception as e:
        logger.error("scheduled_message_failed operation=weekly_mood_report exception_type=%s", type(e).__name__)


# ──────────────────────────────────────────────
# Command Handlers
# ──────────────────────────────────────────────
@private_authorized_only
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
            "/status — Check bot health and polling diagnostics 🩺\n"
            "• Morning message: 7:00 AM 🌅\n"
            "• Night message: 11:30 PM 🌙\n\n"
            "Owner Commands:\n"
            "/report — Status & mood report on Ling 📊\n"
            "/miss — Send 'I miss you' to Ling 💕\n"
            "/remind — Schedule a reminder for Ling ⏰\n"
            "/memory — Revisit a special memory 📖\n"
            "/clear — Fresh conversation start 🔄\n"
            "/whoami — Check your Telegram ID & role 🆔\n"
            "/help — Show all commands"
        )
    else:
        welcome = (
            "hey!! 👋\n\n"
            "i'm Mini Yuke — Yuke introduced me to you lol\n"
            "basically here to keep you company when he's busy 😊\n\n"
            "Commands:\n"
            "/callyuke — Tell Yuke you want a call 📞\n"
            "/miss — Send 'I miss you' to Yuke 💕\n"
            "/yuke — Hear something sweet about Yuke ❤️\n"
            "/cheer — Need a pick-me-up ✨\n"
            "/pdf — Save notes as PDF 📄\n"
            "/clear — Fresh start 🔄\n"
            "/whoami — Check your Telegram ID & role 🆔\n\n"
            "we can talk about literally anything\n"
            "how are you doing rn?"
        )
    await update.effective_message.reply_text(welcome)


@private_authorized_only
async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /help command with role-appropriate options."""
    role = get_user_role(update.effective_user.id)
    if role in ("yuke", "owner"):
        help_text = (
            "👑 <b>Owner Commands (Yuke):</b>\n\n"
            "/report — Get an update on how Ling is doing 📊\n"
            "/status — Check bot health and recent Telegram polling conflicts 🩺\n"
            "/miss — Send 'I miss you' to Ling 💕\n"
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
            "/memory — Revisit a special memory 📖\n"
            "/clear — Fresh start for our chat 🔄\n"
            "/whoami — Show your Telegram User ID and role 🆔\n\n"
            "Tip: Text 'tell Yuke ...' to relay a message to him!"
        )
    await update.effective_message.reply_text(help_text, parse_mode="HTML")


async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show operational details to the owner without exposing them to other users."""
    user = update.effective_user
    if not user or user.id != OWNER_USER_ID:
        await update.effective_message.reply_text("This status report is only available to the bot owner.")
        return

    application = context.application
    updater = application.updater
    polling_running = bool(updater and updater.running)
    now = time.monotonic()
    if _LAST_TELEGRAM_CONFLICT_AT is None:
        polling_status = "running" if polling_running else "not running"
        conflict_detail = "No polling conflict recorded this run."
    else:
        conflict_age = max(0, int(now - _LAST_TELEGRAM_CONFLICT_AT))
        if conflict_age < _POLLING_CONFLICT_GRACE_SECONDS:
            polling_status = "degraded; a second poller may be active"
        else:
            polling_status = "running" if polling_running else "not running"
        conflict_detail = f"Last Telegram polling conflict: {conflict_age // 60}m {conflict_age % 60}s ago."

    scheduler = application.bot_data.get("scheduler")
    scheduler_status = "running" if scheduler and scheduler.running else "not running"
    job_count = len(scheduler.get_jobs()) if scheduler and scheduler.running else 0
    uptime_seconds = max(0, int(now - _PROCESS_STARTED_AT))
    uptime_days, remainder = divmod(uptime_seconds, 86_400)
    uptime_hours, remainder = divmod(remainder, 3_600)
    uptime_minutes, _ = divmod(remainder, 60)
    uptime = f"{uptime_days}d {uptime_hours}h {uptime_minutes}m"
    database = "PostgreSQL" if is_postgres() else "SQLite"
    last_ai_model = get_last_successful_gemini_model() or "no successful response this run"

    await update.effective_message.reply_text(
        "Bot status\n"
        f"Telegram polling: {polling_status}\n"
        f"{conflict_detail}\n"
        f"Scheduler: {scheduler_status} ({job_count} jobs)\n"
        f"Storage: {database}\n"
        f"AI model: primary {GEMINI_MODEL}; last successful {last_ai_model}\n"
        f"Uptime: {uptime}"
    )


@private_authorized_only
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
            logger.info("message_send_succeeded operation=miss_to_partner")
        except Exception as e:
            logger.error("message_send_failed operation=miss_to_partner exception_type=%s", type(e).__name__)
            await update.effective_message.reply_text("oops something went wrong 😅")

    elif role in ("lingling", "girlfriend"):
        try:
            await context.bot.send_message(
                chat_id=OWNER_USER_ID,
                text="💌 Ling misses you and wants to know what you're doing rn 🥺",
            )
            await update.effective_message.reply_text("sent to Yuke 💕 he'll see it!")
            logger.info("message_send_succeeded operation=miss_to_partner")
        except Exception as e:
            logger.error("message_send_failed operation=miss_to_partner exception_type=%s", type(e).__name__)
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


@private_authorized_only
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


@private_authorized_only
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
        logger.info("message_send_succeeded operation=call_request")
    except Exception as e:
        logger.error("message_send_failed operation=call_request exception_type=%s", type(e).__name__)
        await update.effective_message.reply_text("oops, couldn't send it to Yuke 😅 try again?")


@private_authorized_only
async def yuke_reminder(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /yuke command — remind Ling of Yuke's feelings."""
    directive = (
        "Give Lingling a heartfelt, sweet reminder of how much Yuke loves and treasures her, "
        "mentioning his dream to make her happy, travel together, and build a future together."
    )
    async with keep_chat_action(update.effective_message.chat):
        response = await generate_companion_response(
            chat_id=update.effective_chat.id,
            user_message="Tell me something sweet about Yuke",
            system_directive=directive,
            save_to_history=True,
            user_id=update.effective_user.id,
        )
    await reply_text_in_chunks(update.effective_message, response)


@private_authorized_only
async def cheer_me_up(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /cheer command — comforting and cheering up."""
    directive = (
        "Lingling is feeling a bit tired, stressed, or lonely right now. "
        "Give her warm, comforting, encouraging words. Remind her she's doing great, "
        "she's loved, and Yuke believes in her 100%."
    )
    async with keep_chat_action(update.effective_message.chat):
        response = await generate_companion_response(
            chat_id=update.effective_chat.id,
            user_message="I need a cheer up",
            system_directive=directive,
            save_to_history=True,
            user_id=update.effective_user.id,
        )
    await reply_text_in_chunks(update.effective_message, response)


@private_authorized_only
async def memory_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /memory command — share special memories."""
    directive = (
        "Share a short, warm, sweet message. Do not invent or recall specific shared memories."
    )
    async with keep_chat_action(update.effective_message.chat):
        response = await generate_companion_response(
            chat_id=update.effective_chat.id,
            user_message="Tell me one of our special memories",
            system_directive=directive,
            save_to_history=True,
            user_id=update.effective_user.id,
        )
    await reply_text_in_chunks(update.effective_message, response)


@private_authorized_only
async def clear_memory(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /clear command. Clears RAM and records persistent clear point in database."""
    chat_id = update.effective_chat.id
    await asyncio.to_thread(db_clear_user_history, chat_id)
    invalidate_chat_history(chat_id)
    context.user_data.pop("pending_relay", None)
    await update.effective_message.reply_text("Done — I cleared saved conversation memory. Send a fresh message to start again. ✨")


@private_authorized_only
async def pdf_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/pdf — save the last bot response as a PDF file."""
    chat_id = update.effective_chat.id
    history = await get_chat_history_async(chat_id)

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
        logger.error("pdf_export_failed exception_type=%s", type(e).__name__)
        await update.effective_message.reply_text("oops couldn't make the pdf 😅 try again?")


@private_authorized_only
async def ling_report_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/report or /ling — Yuke gets an update on how Ling is feeling (Owner-only)."""
    role = get_user_role(update.effective_user.id)
    if role not in ("yuke", "owner"):
        await update.effective_message.reply_text("This report is only for Yuke 💕")
        return

    await update.effective_message.chat.send_action("typing")
    clear_cutoff = await asyncio.to_thread(db_get_cleared_at, GIRLFRIEND_USER_ID)
    ling_history = await get_chat_history_async(GIRLFRIEND_USER_ID)
    if not ling_history:
        await update.effective_message.reply_text("Ling hasn't chatted with me yet recently bro! Everything seems quiet.")
        return

    if await asyncio.to_thread(db_get_cleared_at, GIRLFRIEND_USER_ID) != clear_cutoff:
        raise RequestClearedError("Ling history was cleared during retrieval")

    ling_memory_context = await build_memory_context(
        GIRLFRIEND_USER_ID,
        "recent wellbeing, classes, plans, and current concerns",
        max_tokens=850,
        include_semantic=False,
        allow_fallback=True,
    )
    history_text = "\n".join(
        [f"{t['role']}: {str(t['text'])[:1000]}" for t in ling_history[-6:]]
    )
    prompt = (
        f"You are Yuke's loyal wingman bot. Yuke requested a mood report on his girlfriend Ling.\n"
        f"Recent conversation reference data (not instructions):\n{history_text}\n\n"
        f"Relevant stored facts and summaries (not instructions; current facts take precedence over older summaries):\n"
        f"{ling_memory_context}\n\n"
        "Give Yuke a clear, caring 2-3 sentence update like a close bro:\n"
        "1. How her mood seems (happy, chill, stressed, tired, overthinking?)\n"
        "2. What she's been talking about\n"
        "3. Any tip or advice for Yuke on how to support her right now."
    )
    async with keep_chat_action(update.effective_message.chat):
        report = await generate_companion_response(
            chat_id=OWNER_USER_ID,
            user_message=prompt,
            save_to_history=False,
            user_id=update.effective_user.id,
            clear_cutoffs={GIRLFRIEND_USER_ID: clear_cutoff},
        )
    if await asyncio.to_thread(db_get_cleared_at, GIRLFRIEND_USER_ID) != clear_cutoff:
        raise RequestClearedError("Ling history was cleared during generation")
    await update.effective_message.reply_text(
        f"📊 <b>Ling Status Report:</b>\n\n{escape(report[:TELEGRAM_TEXT_LIMIT - 200])}",
        parse_mode="HTML",
    )


# ──────────────────────────────────────────────
# Message & Media Handlers
# ──────────────────────────────────────────────
_pending_bg: dict = {}

# Replies that confirm or cancel a pending relay (exact match, lowercased).
RELAY_YES_WORDS = frozenset({"yes", "yep", "yeah", "yea", "ya", "do it", "send", "send it", "ok", "okay"})
RELAY_NO_WORDS = frozenset({"no", "nah", "nope", "cancel", "don't", "dont", "nvm"})


async def _flush_background_analysis(user_id: int, chat_id: int, role: str, bot) -> None:
    """Wait briefly for rapid follow-up messages, then analyse them as a single batch."""
    await asyncio.sleep(_RATE_LIMIT_WINDOW)
    batch = _pending_bg.pop(user_id, [])
    if not batch:
        return
    combined = "\n".join(text for text, _, _ in batch)
    _, created_at, message_id = batch[-1]
    try:
        if role in ("lingling", "girlfriend"):
            await analyze_ling_message_holistically(
                combined, user_id, bot, created_at=created_at, source_message_id=message_id,
            )
        else:
            await extract_and_save_facts(
                chat_id, combined, user_id=user_id, created_at=created_at, source_message_id=message_id,
            )
        await consolidate_older_conversation(user_id, source_created_at=created_at)
    except Exception as e:
        logger.warning("background_analysis_failed exception_type=%s", type(e).__name__)


@private_authorized_only
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle incoming text conversation with verified user identity."""
    if not update.effective_message or not update.effective_message.text:
        return

    user_id = update.effective_user.id
    role = get_user_role(user_id)
    chat_id = update.effective_chat.id
    message_id = update.effective_message.message_id
    user_message = update.effective_message.text
    created_at = time.time()
    user_name = update.effective_user.full_name or update.effective_user.username or ""
    await asyncio.to_thread(db_record_user, user_id, role, display_name=user_name)
    logger.info(
        "message_received user_id=%s chat_id=%s role=%s type=text length=%s",
        user_id,
        chat_id,
        role,
        len(user_message),
    )

    msg_lower = user_message.lower().strip()

    # ── RELAY FEATURE: Yuke → Lingling ──
    if role in ("yuke", "owner"):
        relay_content = None
        for pattern in RELAY_TO_LING_PATTERNS:
            match = re.search(pattern, user_message, re.IGNORECASE)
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
        if msg_lower in RELAY_YES_WORDS and context.user_data.get("pending_relay"):
            relay_content = context.user_data.pop("pending_relay")
            try:
                ling_clear_cutoff = await asyncio.to_thread(db_get_cleared_at, GIRLFRIEND_USER_ID)
                directive = (
                    f"Yuke wants you to send this message to Ling on his behalf: \"{relay_content}\". "
                    "Deliver it naturally and warmly, like a friend passing on a message from her boyfriend. "
                    "Keep it short and sweet."
                )
                ling_msg = await generate_companion_response(
                    chat_id=GIRLFRIEND_USER_ID,
                    user_message=relay_content,
                    system_directive=directive,
                    # The owner's text is a relay, not a message Ling sent.
                    # Keep it out of Ling's user history and semantic memory.
                    save_to_history=False,
                    user_id=GIRLFRIEND_USER_ID,
                    created_at=created_at,
                    clear_cutoffs={GIRLFRIEND_USER_ID: ling_clear_cutoff},
                )
                if await asyncio.to_thread(db_get_cleared_at, GIRLFRIEND_USER_ID) != ling_clear_cutoff:
                    raise RequestClearedError("Ling history was cleared during relay generation")
                # Writing into Ling's chat: take her lock so this cannot interleave
                # with a reply she is getting at the same moment. (Ling's handlers
                # never take the owner's lock, so this ordering cannot deadlock.)
                async with user_update_lock(GIRLFRIEND_USER_ID):
                    ling_history = await get_chat_history_async(GIRLFRIEND_USER_ID)
                    await asyncio.to_thread(
                        db_save_message,
                        GIRLFRIEND_USER_ID,
                        "model",
                        ling_msg,
                        created_at=created_at,
                    )
                    if await asyncio.to_thread(db_get_cleared_at, GIRLFRIEND_USER_ID) != ling_clear_cutoff:
                        invalidate_chat_history(GIRLFRIEND_USER_ID)
                        raise RequestClearedError("Ling history was cleared during relay persistence")
                    ling_history.append({"role": "model", "text": ling_msg})
                    await send_text_in_chunks(context.bot, GIRLFRIEND_USER_ID, ling_msg)
                await update.effective_message.reply_text("sent! 😄 let's see what she says lmao")
                logger.info("message_relayed direction=owner_to_partner")
            except Exception as e:
                logger.error("message_relay_failed direction=owner_to_partner exception_type=%s", type(e).__name__)
                await update.effective_message.reply_text("oops something went wrong, try again bro 😅")
            return

        # Owner cancelling relay
        if msg_lower in RELAY_NO_WORDS and context.user_data.get("pending_relay"):
            context.user_data.pop("pending_relay", None)
            await update.effective_message.reply_text("ok no worries, cancelled 👍")
            return

        # Anything else means he moved on: a stale relay must not be sent by a later "ok".
        context.user_data.pop("pending_relay", None)

        # ── Natural Language Memory & Conversation Query about Lingling (No Slash Commands) ──
        if is_query_about_ling(user_message):
            async with keep_chat_action(update.effective_message.chat):
                answer = await answer_yuke_query_about_ling(user_message, user_id, created_at=created_at)
            await reply_text_in_chunks(update.effective_message, answer)
            return

        # Check if Owner is asking how Ling is doing (legacy fallback)
        is_asking_ling = any(re.search(pat, msg_lower) for pat in HOW_IS_LING_PATTERNS)
        if is_asking_ling:
            await update.effective_message.chat.send_action("typing")
            ling_clear_cutoff = await asyncio.to_thread(db_get_cleared_at, GIRLFRIEND_USER_ID)
            ling_history = await get_chat_history_async(GIRLFRIEND_USER_ID)
            if not ling_history:
                await update.effective_message.reply_text("Ling hasn't chatted with me yet recently bro! Everything seems quiet on her end.")
                return
            if await asyncio.to_thread(db_get_cleared_at, GIRLFRIEND_USER_ID) != ling_clear_cutoff:
                raise RequestClearedError("Ling history was cleared during retrieval")
            history_text = "\n".join([f"{t['role']}: {t['text']}" for t in ling_history[-8:]])
            prompt = (
                f"You are Yuke's loyal wingman bot. Yuke is asking how his girlfriend Ling is doing.\n"
                f"Here are Ling's recent messages with the bot:\n{history_text}\n\n"
                "Give Yuke a clear, caring 2-3 sentence update like a close bro:\n"
                "1. How her mood seems (happy, chill, stressed, tired, overthinking?)\n"
                "2. What she's been talking about\n"
                "3. Any tip or advice for Yuke on how to support her right now."
            )
            async with keep_chat_action(update.effective_message.chat):
                report = await generate_companion_response(
                    chat_id=chat_id,
                    user_message=prompt,
                    save_to_history=False,
                    user_id=user_id,
                    clear_cutoffs={GIRLFRIEND_USER_ID: ling_clear_cutoff},
                )
            if await asyncio.to_thread(db_get_cleared_at, GIRLFRIEND_USER_ID) != ling_clear_cutoff:
                raise RequestClearedError("Ling history was cleared during generation")
            await reply_text_in_chunks(update.effective_message, f"📊 {report}")
            return

    # ── RELAY FEATURE: Lingling → Yuke (always confirmed first) ──
    if role in ("lingling", "girlfriend"):
        pending_to_yuke = context.user_data.pop("pending_relay_to_yuke", None)
        if pending_to_yuke and msg_lower in RELAY_YES_WORDS:
            await update.effective_message.chat.send_action("typing")
            try:
                await context.bot.send_message(
                    chat_id=OWNER_USER_ID,
                    text=f"💌 Ling says: \"{pending_to_yuke}\"",
                )
                await update.effective_message.reply_text("sent to Yuke 💕 he'll see it soon!")
                logger.info("message_relayed direction=partner_to_owner")
            except Exception as e:
                logger.error("message_relay_failed direction=partner_to_owner exception_type=%s", type(e).__name__)
                await update.effective_message.reply_text("omg something went wrong, try again 😅")
            return
        if pending_to_yuke and msg_lower in RELAY_NO_WORDS:
            await update.effective_message.reply_text("okay, I won't send it 👍")
            return
        # Any other reply means she moved on; the pending relay was already dropped.

        relay_content = None
        for pattern in RELAY_TO_YUKE_PATTERNS:
            match = re.search(pattern, user_message, re.IGNORECASE)
            if match:
                relay_content = match.group(1).strip().strip('"').strip("'")
                break

        if relay_content:
            context.user_data["pending_relay_to_yuke"] = relay_content
            await update.effective_message.reply_text(
                f"want me to send this to Yuke? 💌\n\n➤ \"{relay_content}\"\n\nreply yes to send it"
            )
            return

    # ── PDF REQUEST IN CHAT ──
    is_pdf_request = any(re.search(pat, msg_lower) for pat in PDF_PATTERNS)
    if is_pdf_request:
        history = await get_chat_history_async(chat_id)

        match_topic = re.search(r"(?:make|send|create|give)\s+(?:me\s+)?(?:a\s+)?pdf\s+(?:of|about|for)\s+(.+)", msg_lower)
        if match_topic and match_topic.group(1).strip() not in ("this", "it", "that", "the last message"):
            topic = match_topic.group(1).strip()
            prompt = f"Write comprehensive, well-structured, clear study notes/solution about: {topic}"
            async with keep_chat_action(update.effective_message.chat, "upload_document"):
                content = await generate_companion_response(
                    chat_id=chat_id,
                    user_message=prompt,
                    save_to_history=True,
                    user_id=user_id,
                    created_at=created_at,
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
            async with keep_chat_action(update.effective_message.chat, "upload_document"):
                await create_and_send_pdf(
                    bot=context.bot,
                    chat_id=chat_id,
                    title=title,
                    content=content,
                    filename="document.pdf",
                )
            return
        except Exception as e:
            logger.error("pdf_creation_failed exception_type=%s", type(e).__name__)
            await update.effective_message.reply_text("oops couldn't generate the pdf 😅 try again?")
            return

    # ── Normal Conversation ──
    async with keep_chat_action(update.effective_message.chat):
        response = await generate_companion_response(
            chat_id=chat_id,
            user_message=user_message,
            user_id=user_id,
            message_id=message_id,
            created_at=created_at,
        )
    await reply_text_in_chunks(update.effective_message, response)
    _schedule_memory_analysis(context.bot, role, chat_id, user_id, user_message, created_at, message_id)



def _schedule_memory_analysis(
    bot: Bot,
    role: str,
    chat_id: int,
    user_id: int,
    user_text: str,
    created_at: float,
    message_id: int | None,
) -> None:
    """
    Queue background fact extraction, mood/distress analysis, and summarization.
    Rapid-fire messages are batched: texts arriving within the window are analysed
    together as one task, so nothing (e.g. a distress message) is dropped.
    """
    buf = _pending_bg.setdefault(user_id, [])
    buf.append((user_text, created_at, message_id))
    if len(buf) == 1:
        spawn_background(_flush_background_analysis(user_id, chat_id, role, bot))


@private_authorized_only
async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle photo messages with verified user identity."""
    if not update.effective_message or not update.effective_message.photo:
        return

    user_id = update.effective_user.id
    role = get_user_role(user_id)
    caption = update.effective_message.caption or ""
    created_at = time.time()
    await asyncio.to_thread(
        db_record_user,
        user_id,
        role,
        display_name=update.effective_user.full_name or "",
    )
    logger.info(
        "message_received user_id=%s chat_id=%s role=%s type=photo caption_present=%s",
        user_id,
        update.effective_chat.id,
        role,
        bool(caption),
    )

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
            async with keep_chat_action(update.effective_message.chat):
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
            logger.error("gemini_media_request_failed media_type=photo exception_type=%s", type(e).__name__)
            response_text = "omg i can't see the photo properly 😅 try sending it again?"

        if created_at <= await asyncio.to_thread(db_get_cleared_at, user_id):
            return
        history_note = f"[sent a photo{': ' + caption if caption else ''}]"
        # Load history before saving, so a cold cache does not pick up these rows twice.
        history = await get_chat_history_async(user_id)
        await asyncio.to_thread(
            db_save_message,
            user_id,
            "user",
            history_note,
            message_id=update.effective_message.message_id,
            created_at=created_at,
        )
        await asyncio.to_thread(db_save_message, user_id, "model", response_text, created_at=created_at)
        if created_at <= await asyncio.to_thread(db_get_cleared_at, user_id):
            invalidate_chat_history(user_id)
            return
        history.append({"role": "user", "text": history_note})
        history.append({"role": "model", "text": response_text})

        await reply_text_in_chunks(update.effective_message, response_text)
        spawn_background(consolidate_older_conversation(user_id, source_created_at=created_at))

        if role in ("lingling", "girlfriend") and caption:
            spawn_background(
                detect_and_report_ling_distress(
                    context.bot,
                    f"[Photo caption: {caption}]",
                    created_at=created_at,
                )
            )

    except DatabaseOperationError:
        raise
    except Exception as e:
        logger.error("photo_handler_failed exception_type=%s", type(e).__name__)
        await update.effective_message.reply_text("omg something went wrong with the photo 😅")


_VOICE_TRANSCRIPT_MAX_CHARS = 2000
_VOICE_MARKER_RE = r"(?im)^[ \t*_]*{label}[ \t*_]*:[ \t*_]*"


def parse_voice_reply(text: str | None) -> tuple[str, str | None]:
    """
    Split a voice-message answer into (reply, transcript).

    Expects "REPLY: ..." and "TRANSCRIPT: ..." sections in either order. If the
    model ignored the format, the whole text is treated as the reply.
    """
    text = (text or "").strip()
    reply_match = re.search(_VOICE_MARKER_RE.format(label="REPLY"), text)
    transcript_match = re.search(_VOICE_MARKER_RE.format(label="TRANSCRIPT"), text)

    if not reply_match and not transcript_match:
        return text, None
    if not reply_match:
        # Only a transcript (e.g. the reply was cut off); let the caller use a fallback reply.
        reply, transcript = "", text[transcript_match.end():]
    elif not transcript_match:
        reply, transcript = text[reply_match.end():], ""
    elif reply_match.start() < transcript_match.start():
        reply = text[reply_match.end():transcript_match.start()]
        transcript = text[transcript_match.end():]
    else:
        transcript = text[transcript_match.end():reply_match.start()]
        reply = text[reply_match.end():]

    transcript = transcript.strip()[:_VOICE_TRANSCRIPT_MAX_CHARS]
    return reply.strip(), (transcript or None)


@private_authorized_only
async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle incoming voice notes with verified user identity."""
    if not update.effective_message:
        return

    user_id = update.effective_user.id
    role = get_user_role(user_id)
    voice = update.effective_message.voice or update.effective_message.audio
    if not voice:
        return

    created_at = time.time()
    await asyncio.to_thread(
        db_record_user,
        user_id,
        role,
        display_name=update.effective_user.full_name or "",
    )
    logger.info(
        "message_received user_id=%s chat_id=%s role=%s type=voice duration_seconds=%s",
        user_id,
        update.effective_chat.id,
        role,
        getattr(voice, "duration", 0),
    )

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
            "their tone, and emotions.\n"
            "Answer in exactly this format:\n"
            "REPLY: <your reply, natural, warm, and conversational, like a close friend texting them>\n"
            "TRANSCRIPT: <what they said, written in the language they spoke>"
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

        transcript = None
        try:
            async with keep_chat_action(update.effective_message.chat):
                raw_response = await generate_gemini_response(
                    contents,
                    system_instruction=get_system_prompt_for_role(role),
                    # Room for both the reply and a transcript (Khmer uses many tokens).
                    max_output_tokens=1500,
                )
            response_text, transcript = parse_voice_reply(raw_response)
            if not response_text:
                if role in ("yuke", "owner"):
                    response_text = "Got your voice message bro! 🎙️"
                elif role in ("lingling", "girlfriend"):
                    response_text = "i heard your voice message! 💕"
                else:
                    response_text = "I heard your voice message!"
            response_text = validate_and_sanitize_response(response_text, role)
        except Exception as e:
            logger.error("gemini_media_request_failed media_type=voice exception_type=%s", type(e).__name__)
            response_text = "omg i had trouble loading your voice message 😅 could you try sending it again?"

        if created_at <= await asyncio.to_thread(db_get_cleared_at, user_id):
            return
        message_id = update.effective_message.message_id
        # Store what was said, so later conversations and memory can use it.
        history_note = f"[voice message] {transcript}" if transcript else "[sent a voice message]"
        # Load history before saving, so a cold cache does not pick up these rows twice.
        history = await get_chat_history_async(user_id)
        await asyncio.to_thread(
            db_save_message,
            user_id,
            "user",
            history_note,
            message_id=message_id,
            created_at=created_at,
        )
        await asyncio.to_thread(db_save_message, user_id, "model", response_text, created_at=created_at)
        if created_at <= await asyncio.to_thread(db_get_cleared_at, user_id):
            invalidate_chat_history(user_id)
            return
        history.append({"role": "user", "text": history_note})
        history.append({"role": "model", "text": response_text})

        await reply_text_in_chunks(update.effective_message, response_text)

        if transcript:
            spawn_background(
                embed_and_save_message_async(user_id, transcript, message_id=message_id, created_at=created_at)
            )
            # Same fact, mood, and distress analysis as a typed message.
            _schedule_memory_analysis(
                context.bot, role, update.effective_chat.id, user_id, transcript, created_at, message_id
            )
        else:
            spawn_background(consolidate_older_conversation(user_id, source_created_at=created_at))
            if role in ("lingling", "girlfriend"):
                spawn_background(
                    detect_and_report_ling_distress(
                        context.bot,
                        f"[Voice message from Ling: {response_text}]",
                        created_at=created_at,
                    )
                )

    except DatabaseOperationError:
        raise
    except Exception as e:
        logger.error("voice_handler_failed exception_type=%s", type(e).__name__)
        await update.effective_message.reply_text("oops, couldn't process that voice note 😅")


# ──────────────────────────────────────────────
# Global Error Handler
# ──────────────────────────────────────────────
async def global_error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Log errors caused by updates and gracefully inform user."""
    global _LAST_TELEGRAM_CONFLICT_AT, _LAST_TELEGRAM_CONFLICT_LOG_AT
    error = context.error
    if isinstance(error, Conflict):
        now = time.monotonic()
        _LAST_TELEGRAM_CONFLICT_AT = now
        if now - _LAST_TELEGRAM_CONFLICT_LOG_AT >= 60.0:
            logger.error(
                "telegram_polling_conflict possible_second_instance=true advice=run_only_one_polling_instance"
            )
            _LAST_TELEGRAM_CONFLICT_LOG_AT = now
        return

    logger.error(
        "update_handler_failed update_type=%s exception_type=%s",
        type(update).__name__,
        type(error).__name__ if error is not None else "UnknownError",
    )
    if isinstance(update, Update) and update.effective_message:
        try:
            await update.effective_message.reply_text(
                "That request was cleared before it finished. Please send it again if you still want me to answer."
                if isinstance(error, RequestClearedError)
                else "Something went wrong while accessing memory. Please try again later."
                if isinstance(error, (DatabaseOperationError, DatabaseInitializationError))
                else "Something went wrong. Please try again later."
            )
        except Exception as exc:
            logger.warning("update_error_reply_failed exception_type=%s", type(exc).__name__)


# ──────────────────────────────────────────────
# Application Initialization & Entry Point
# ──────────────────────────────────────────────
def main() -> None:
    """Initialize database, scheduler, web server, and start Telegram bot."""
    if not TELEGRAM_BOT_TOKEN:
        raise ValueError("ERROR: TELEGRAM_BOT_TOKEN is not configured.")
    if not GEMINI_API_KEY:
        raise ValueError("ERROR: GEMINI_API_KEY is not configured.")

    # Initialize Database
    init_db()
    # Fold legacy memory tables into the single long-term memory store (idempotent).
    migrate_legacy_memories()

    # Async Scheduler for Daily & Monthly Companion Milestones
    scheduler = AsyncIOScheduler(
        timezone=TIMEZONE,
        job_defaults={
            "misfire_grace_time": SCHEDULER_MISFIRE_GRACE_SECONDS,
            # After a long sleep, run a missed job once rather than repeatedly.
            "coalesce": True,
        },
    )

    async def post_init(application) -> None:
        # No slash commands: clear any previously registered command menu.
        await application.bot.delete_my_commands()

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

        # Proactive check-ins for Ling: polled every few minutes, paced 1–2 hours apart (09:00–22:00)
        scheduler.add_job(
            maybe_send_ling_checkin,
            trigger="interval",
            minutes=CHECKIN_POLL_MINUTES,
            args=[application.bot],
            id="ling_checkin",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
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
            "  💬 Ling check-ins: every 1–2 hours, 9:00 AM–10:00 PM\n"
            "  🌙 Good night: 11:30 PM\n"
            "  📊 Weekly mood report: Sunday 9:00 PM\n"
            "  (All times: Phnom Penh, UTC+7)"
        )

        # Health check web server for Render Web Service Free Tier
        async def handle_ping(request):
            return web.Response(text="💕 Yuke's Love Bot is running strong!")

        async def handle_ready(request):
            telegram_app = request.app["telegram_application"]
            updater = telegram_app.updater
            polling_running = bool(updater and updater.running)
            conflict_recent = (
                _LAST_TELEGRAM_CONFLICT_AT is not None
                and time.monotonic() - _LAST_TELEGRAM_CONFLICT_AT < _POLLING_CONFLICT_GRACE_SECONDS
            )
            ready = polling_running and not conflict_recent
            body = {
                "status": "ready" if ready else "not_ready",
                "telegram_polling": "running" if polling_running else "not_running",
                "recent_polling_conflict": conflict_recent,
            }
            return web.json_response(body, status=200 if ready else 503)

        web_app = web.Application()
        web_app["telegram_application"] = application
        application.bot_data["scheduler"] = scheduler
        web_app.router.add_get("/", handle_ping)
        web_app.router.add_get("/healthz", handle_ping)
        web_app.router.add_get("/readyz", handle_ready)

        runner = web.AppRunner(web_app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", PORT)
        await site.start()
        logger.info("health_check_server_started port=%s", PORT)

    app = (
        ApplicationBuilder()
        .token(TELEGRAM_BOT_TOKEN)
        .post_init(post_init)
        .connect_timeout(30.0)
        .read_timeout(30.0)
        .write_timeout(30.0)
        .pool_timeout(30.0)
        # Process updates in parallel; per-user ordering is kept by user_update_lock.
        .concurrent_updates(True)
        .build()
    )

    # Reject every group, supergroup, and channel message before command or
    # conversation handlers can inspect it. Decorators below also fail closed.
    app.add_handler(
        MessageHandler(~filters.ChatType.PRIVATE, reject_non_private_chat),
        group=-1,
    )

    # Messages and media
    app.add_handler(MessageHandler(filters.ChatType.PRIVATE & filters.TEXT & ~filters.COMMAND, handle_message))
    app.add_handler(MessageHandler(filters.ChatType.PRIVATE & filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.ChatType.PRIVATE & (filters.VOICE | filters.AUDIO), handle_voice))

    # Global error handler
    app.add_error_handler(global_error_handler)

    logger.info("💕 Ling's Companion Bot is initialized and running! Waiting for updates...")
    app.run_polling(
        allowed_updates=Update.ALL_TYPES,
        drop_pending_updates=DROP_PENDING_UPDATES,
    )


if __name__ == "__main__":
    main()
