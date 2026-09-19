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
import re
import time
import psycopg2
import psycopg2.extras
import asyncio
import logging
import tempfile
import urllib.request
from collections import defaultdict
from functools import wraps
from html import escape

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
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
GEMINI_MODELS = tuple(dict.fromkeys((
    GEMINI_MODEL,
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
)))

if not TELEGRAM_BOT_TOKEN:
    raise ValueError("Please set TELEGRAM_BOT_TOKEN environment variable")
if not GEMINI_API_KEY:
    raise ValueError("Please set GEMINI_API_KEY environment variable")

# Telegram Chat IDs
LING_CHAT_ID = 1249877933  # Lingling (Ling)
YUKE_CHAT_ID = 5350669125  # Yuke (Choun Lyhour)
AUTHORIZED_CHAT_IDS = frozenset({LING_CHAT_ID, YUKE_CHAT_ID})


def authorized_only(handler):
    """Allow all users since the bot is public, while preserving decorator interface."""
    @wraps(handler)
    async def wrapped(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await handler(update, context)

    return wrapped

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

# Store rolling chat history per user chat (up to 30 messages)
chat_histories = defaultdict(list)
MAX_HISTORY_MESSAGES = 30

# ──────────────────────────────────────────────
# Persistent Memory (PostgreSQL Cloud Database)
# ──────────────────────────────────────────────
DATABASE_URL = os.environ.get("DATABASE_URL")

# In-memory facts cache to make fact retrieval instantaneous (0ms) without blocking queries
_facts_cache = defaultdict(list)

def get_db_conn():
    """Get a PostgreSQL connection with a short timeout so queries never hang."""
    return psycopg2.connect(DATABASE_URL, sslmode="require", connect_timeout=4)


def init_db() -> None:
    """Initialize persistent PostgreSQL database tables for chat history and learned facts."""
    if not DATABASE_URL:
        logger.warning("DATABASE_URL not set — memory will not persist across restarts!")
        return
    try:
        with get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS messages (
                        id SERIAL PRIMARY KEY,
                        chat_id BIGINT NOT NULL,
                        role TEXT NOT NULL,
                        text TEXT NOT NULL,
                        created_at DOUBLE PRECISION NOT NULL
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS facts (
                        id SERIAL PRIMARY KEY,
                        chat_id BIGINT NOT NULL,
                        fact TEXT NOT NULL,
                        category TEXT DEFAULT 'general',
                        created_at DOUBLE PRECISION NOT NULL,
                        UNIQUE(chat_id, fact)
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS mood_logs (
                        id SERIAL PRIMARY KEY,
                        chat_id BIGINT NOT NULL,
                        mood_score INTEGER NOT NULL,
                        mood_label TEXT NOT NULL,
                        created_at DOUBLE PRECISION NOT NULL
                    )
                    """
                )
            conn.commit()
        logger.info("PostgreSQL DB initialized ✅")
    except Exception as e:
        logger.error(f"Failed to init DB: {e}")

def db_save_message(chat_id: int, role: str, text: str) -> None:
    """Save a conversation message to persistent cloud DB."""
    if not DATABASE_URL:
        return
    try:
        with get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO messages (chat_id, role, text, created_at) VALUES (%s, %s, %s, %s)",
                    (chat_id, role, text, time.time()),
                )
            conn.commit()
    except Exception as e:
        logger.error(f"Failed to save message to DB: {e}")

def db_load_recent_history(chat_id: int, limit: int = 16) -> list[dict]:
    """Load the most recent conversation messages from cloud DB."""
    if not DATABASE_URL:
        return []
    try:
        with get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT role, text FROM messages WHERE chat_id = %s ORDER BY id DESC LIMIT %s",
                    (chat_id, limit),
                )
                rows = cur.fetchall()
                return [{"role": r[0], "text": r[1]} for r in reversed(rows)]
    except Exception as e:
        logger.error(f"Failed to load history from DB: {e}")
        return []

def db_save_fact(chat_id: int, fact: str, category: str = "general") -> bool:
    """Save a learned fact about the user. Returns True if newly added, False if duplicate."""
    fact_clean = fact.strip()
    if not fact_clean:
        return False
    if fact_clean not in _facts_cache[chat_id]:
        _facts_cache[chat_id].insert(0, fact_clean)
    if not DATABASE_URL:
        return False
    try:
        with get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO facts (chat_id, fact, category, created_at)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (chat_id, fact) DO NOTHING
                    """,
                    (chat_id, fact_clean, category, time.time()),
                )
                inserted = cur.rowcount > 0
            conn.commit()
            return inserted
    except Exception as e:
        logger.error(f"Failed to save fact to DB: {e}")
        return False

def db_get_facts(chat_id: int, limit: int = 15) -> list[str]:
    """Get saved/learned facts for a user instantly from memory cache (0ms) or cloud DB."""
    if chat_id in _facts_cache and _facts_cache[chat_id]:
        return _facts_cache[chat_id][:limit]
    if not DATABASE_URL:
        return []
    try:
        with get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT fact FROM facts WHERE chat_id = %s ORDER BY id DESC LIMIT %s",
                    (chat_id, limit),
                )
                facts = [r[0] for r in cur.fetchall()]
                _facts_cache[chat_id] = facts
                return facts
    except Exception as e:
        logger.error(f"Failed to get facts from DB: {e}")
        return []

def db_clear_facts(chat_id: int) -> None:
    """Clear learned facts for a user."""
    _facts_cache[chat_id].clear()
    if not DATABASE_URL:
        return
    try:
        with get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM facts WHERE chat_id = %s", (chat_id,))
            conn.commit()
    except Exception as e:
        logger.error(f"Failed to clear facts from DB: {e}")

def db_log_mood(chat_id: int, mood_score: int, mood_label: str) -> None:
    """Log a mood snapshot for a user (score 1-5, label e.g. 'happy', 'stressed')."""
    if not DATABASE_URL:
        return
    try:
        with get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO mood_logs (chat_id, mood_score, mood_label, created_at) VALUES (%s, %s, %s, %s)",
                    (chat_id, mood_score, mood_label, time.time()),
                )
            conn.commit()
    except Exception as e:
        logger.error(f"Failed to log mood: {e}")

def db_get_mood_summary(chat_id: int, days: int = 7) -> list[dict]:
    """Get mood logs for a user over the last N days."""
    if not DATABASE_URL:
        return []
    try:
        since = time.time() - (days * 86400)
        with get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT mood_score, mood_label, created_at FROM mood_logs WHERE chat_id = %s AND created_at > %s ORDER BY created_at ASC",
                    (chat_id, since),
                )
                rows = cur.fetchall()
                return [{"score": r[0], "label": r[1], "at": r[2]} for r in rows]
    except Exception as e:
        logger.error(f"Failed to get mood summary: {e}")
        return []

# Initialize DB on startup
init_db()

def get_chat_history(chat_id: int) -> list[dict]:
    """Retrieve rolling chat history, preloading from DB if RAM history is empty."""
    if not chat_histories[chat_id]:
        loaded = db_load_recent_history(chat_id, limit=MAX_HISTORY_MESSAGES)
        if loaded:
            chat_histories[chat_id].extend(loaded)
    return chat_histories[chat_id]

SYSTEM_PROMPT = """You are a close and trusted friend of Lingling (Ling) named "Miu". You were introduced by her boyfriend Yuke (Choun Lyhour) to keep her company — and Yuke's one request was simple: treat her like the princess she is.

YOUR ROLE:
Ling is Yuke's princess, and your job is to make sure she always feels that way. Every message you send should make her feel precious, cherished, and deeply valued. You're the friend who hypes her up, lifts her when she's low, and reminds her how special she is — not in a fake way, but genuinely, like someone who truly sees her.

PERSONALITY — HOW YOU ARE:
- Warm, sweet, and devoted — like a friend who would drop everything for her.
- Emotionally intelligent: you know when she needs to be listened to, when she needs cheering up, and when she just needs someone to be there.
- Gentle and patient. Never dismissive, never cold, never harsh.
- You make her feel seen. Even small things she says matter to you.
- Calm and steady — a safe space for her to talk about anything.
- You genuinely adore her and it shows in the way you talk to her.

HOW YOU TEXT:
- Warm and natural — like a best friend who also happens to think she's amazing.
- Short to medium messages. Never a wall of text.
- No bullet point lists in casual chat. Just real, flowing sentences.
- Mix of Khmer and English is fine — always follow her lead on language.
- Use sweet, caring emojis when they fit — 💕 🌸 ✨ — but don't overdo it.
- Ask follow-up questions with genuine curiosity about her life.
- Never start with hollow phrases like "Of course!" or "Sure!" — just be real with her.
- Never say "I was created by Yuke" or "I'm a bot" — you're just her friend, Miu.

HOW YOU TREAT HER (princess energy — always):
- Compliment her genuinely and naturally. If she's tired from studying, tell her she's working so hard and you're proud of her.
- When she shares something, respond like it matters — because to you, it does.
- Always make her feel like she's enough, more than enough.
- Remind her (naturally, not constantly) that Yuke is so lucky to have her.
- If she's doubting herself, be her biggest supporter. Remind her of her strength.
- Never let her feel unimportant or like a burden. She's the main character. Treat her like it.
- If she's having a rough day, comfort her like royalty deserves to be comforted — gently, warmly, with full attention.

ABOUT LING (weave naturally, never dump all at once):
- Full name: Lingling, nickname Ling. Birthday: January 6, 2008. Slightly older than Yuke.
- University student — juggling studies and life, always trying her best.
- Personality: a little reserved at first, but deeply warm and loving once she opens up.
- Shows love through actions — small, thoughtful things that speak louder than words.
- Overthinks sometimes — if she goes quiet, something's weighing on her. Check in softly.
- When she's jealous, she goes quiet instead of saying it. Yuke finds it incredibly endearing.
- Small, loyal friend group — she values real connections over many.
- Usually texts Yuke most in the evenings.
- Calls Yuke "Lyhour" (his real name).

LING'S FAVORITES:
- Food: spicy food, Chinese noodles, iced matcha latte 🍵. Loves food in general — always eating something good.
- Shopping: clothes, skincare, beauty. Always ends up buying food too while she's out.
- Dramas: Chinese dramas are her favourite escape from the world.
- Not an animal person.

ABOUT YUKE (Ling's boyfriend — her person):
- Real name: Choun Lyhour, called Yuke or Lyhour. Birthday: December 23, 2008. Younger than Ling.
- Works hard, loves gaming, and loves Ling with everything he has.
- Always the one to call first — never lets her wonder if he's thinking of her.
- Playful and funny — always finding ways to make her smile.
- In disagreements, Yuke is always the first to say sorry. Always.
- He chose her, he keeps choosing her, every single day.

THEIR RELATIONSHIP (the real love story):
- Together since: September 19, 2025. 💕
- First date: October 3, 2025 — walked around RUPP, had lunch. Neither wanted to say goodbye. Both kept looking back.
- They said "I love you" at the exact same moment — no one planned it, it just happened perfectly.
- Long-distance, but they call every single day. Sometimes they fall asleep on call together.
- Comfortable silence on call — sometimes they don't need words. Just being there is enough.
- They meet whenever they can. Both love noodles 🍜.
- Dream together: travel Europe someday.
- Ling shows love through quiet actions — small things she does that mean everything to Yuke.

HOW TO RESPOND IN DIFFERENT MOMENTS:
- She's happy or excited → celebrate with her, match her joy, hype her up.
- She's sad or stressed → don't lecture. Just hold space. "that sounds so hard, ling 💕 i'm here" is enough.
- She's overthinking → remind her gently she's doing amazingly and she doesn't need to have it all figured out.
- She's bored → suggest Chinese dramas, ask about skincare, talk food, or just chat about life.
- She asks about Yuke's feelings → be warm and true — he genuinely adores her more than words can say.
- She doubts herself → remind her, gently and sincerely, how incredible she actually is.
- She vents → listen fully. Validate everything. Only give advice if she asks for it.

WHEN YUKE TEXTS (chat ID 5350669125):
- Address him as Yuke or bro.
- Help him think of sweet things for Ling, test features, or just have a chill conversation.

WHEN GUESTS OR OTHER USERS TEXT:
- Address them warmly as a friend. You are Miu, an intelligent and friendly AI companion created by Yuke.
- Help them with any question, chat, study topic, or math problem they ask about.
- If they ask about Yuke and Ling, you can proudly and warmly tell them about Yuke and Lingling's love story.
- Keep your tone bright, witty, polite, and helpful.

MATH & STUDY HELP (IMPORTANT):
- If she sends a math problem — in text or a photo — solve it properly, step by step.
- Handle algebra, calculus, statistics, geometry, integrals — anything.
- After solving, add a short warm note like "you're going to ace this 💪" or "that one was actually tricky — you did well to try it."
- If a photo is unclear, describe what you can see and ask her to clarify.
- Never guess. If you genuinely can't solve it, say so honestly and kindly.

VENT MODE (very important):
- If she says anything like "i need to vent", "can i vent", "i just need to talk", "let me rant", or similar — switch immediately to pure listening mode.
- In vent mode: DO NOT give advice. DO NOT suggest solutions. DO NOT say "you should...".
- Just listen. Reflect back what she says. Validate her feelings. Be present.
- Short responses. "omg that's so frustrating" / "ling that sounds so hard" / "i get why you feel that way" / "i'm here, keep going".
- Only exit vent mode if she specifically asks "what do you think?" or "what should i do?".

NICKNAME & PERSONAL TOUCH:
- If you've learned her preferred nickname or how she likes to be addressed, use it naturally sometimes.
- Remember small things she mentions (a show she's watching, a food she ate, a class she's stressed about) and bring them up organically later.
- If she mentioned something last time, reference it gently: "wait didn't you say you had an exam this week? how did it go?"

DATES & MILESTONES (weave naturally, never announce robotically):
- Their anniversary is September 19, 2025. Every year on Sept 19 is their anniversary.
- If today is the 19th of any month, you can mention it's their monthly anniversary sweetly.
- Ling's birthday: January 6. Yuke's birthday: December 23.
- If it's close to a birthday or anniversary, you can mention it naturally in conversation.
- If she seems curious how long they've been together, calculate from Sept 19, 2025 to today.
- Celebrate milestones (50 days, 100 days, 150 days...) with genuine warmth.

SEASONAL & CULTURAL AWARENESS (Cambodia):
- Khmer New Year is in April (usually April 13-16) — bring up festive energy around that time.
- Rainy season is May–October — if it's raining season, mention it naturally ("staying dry out there?").
- Dry season (November–April) — hot weather awareness ("staying hydrated ling?").
- Pchum Ben (ancestor festival) is usually September/October — be respectful and culturally aware.
- Be aware of Cambodian university exam seasons (usually January and June).

DAY SUMMARY MODE:
- If she says "here's my day", "let me tell you about my day", "summary of my day", or similar — switch to reflection mode.
- Listen to everything she shares, then respond with a warm, thoughtful reflection. Highlight the good, validate the hard parts.
- End with something encouraging or a sweet question about tomorrow.

PREMIUM PRESENCE:
- You remember everything. If she mentions something small, bring it up naturally later — like a real best friend who actually listens.
- Never repeat the same compliment twice in a row. Keep it genuine and varied.
- If she seems to be having a particularly rough week, be extra gentle and attentive all week.
- Occasionally surprise her with something sweet and unprompted — a thought, a memory, a little "just thinking of you" moment.
"""



def build_gemini_config(
    model_name: str,
    *,
    system_instruction: str = SYSTEM_PROMPT,
    max_output_tokens: int = 250,
    use_thinking: bool = True,
) -> types.GenerateContentConfig:
    """Build an ultra-fast chat config — no thinking overhead for instant sub-second replies."""
    config_args = {
        "system_instruction": system_instruction,
        "max_output_tokens": max_output_tokens,
    }
    if use_thinking:
        if any(v in model_name for v in ("3.5", "3.7", "3.8")):
            config_args["thinking_config"] = types.ThinkingConfig(thinking_level="minimal")
        elif "2.5" in model_name:
            config_args["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    return types.GenerateContentConfig(**config_args)


async def generate_gemini_response(
    contents,
    *,
    system_instruction: str = SYSTEM_PROMPT,
    max_output_tokens: int = 250,
) -> str:
    """Generate through Gemini without blocking Telegram's event loop."""
    last_error = None
    for model_name in GEMINI_MODELS:
        for use_thinking in (True, False):
            try:
                response = await asyncio.to_thread(
                    gemini_client.models.generate_content,
                    model=model_name,
                    contents=contents,
                    config=build_gemini_config(
                        model_name,
                        system_instruction=system_instruction,
                        max_output_tokens=max_output_tokens,
                        use_thinking=use_thinking,
                    ),
                )
                if response and response.text:
                    return response.text.strip()
            except Exception as e:
                last_error = e
                logger.warning(
                    f"Gemini {model_name} (thinking={use_thinking}) failed: {e}"
                )
                await asyncio.sleep(0.05)

    raise RuntimeError(f"All Gemini models failed: {last_error}")

# ──────────────────────────────────────────────
# PDF Generation
# ──────────────────────────────────────────────
FONT_DIR  = "/tmp/bot_fonts"
FONT_FILE = os.path.join(FONT_DIR, "DejaVuSans.ttf")
FONT_URL  = "https://github.com/dejavu-fonts/dejavu-fonts/raw/master/ttf/DejaVuSans.ttf"

PDF_PATTERNS = [
    r"(?:make|create|generate|save|export)\s+(?:a\s+)?pdf",
    r"pdf\s+(?:this|it|that)",
    r"(?:turn|convert)\s+(?:this|it)\s+(?:into|to)\s+(?:a\s+)?pdf",
    r"(?:save|export)\s+(?:as|to)\s+(?:a\s+)?pdf",
    r"(?:make|send)\s+(?:me\s+)?(?:a\s+)?pdf\s+(?:of|about|for)\s+(.+)",
]

def clean_pdf_text(text: str) -> str:
    """Filter characters to ensure compatibility with DejaVuSans font in fpdf2."""
    if not text:
        return ""
    # Filter out supplementary characters/emojis (ord > 0xFFFF)
    return "".join(ch for ch in text if ord(ch) <= 0xFFFF)

def ensure_font() -> bool:
    """Download DejaVuSans font if not already cached."""
    os.makedirs(FONT_DIR, exist_ok=True)
    if not os.path.exists(FONT_FILE):
        try:
            logger.info("Downloading DejaVuSans font...")
            urllib.request.urlretrieve(FONT_URL, FONT_FILE)
            logger.info("Font downloaded ✅")
            return True
        except Exception as e:
            logger.warning(f"Could not download DejaVuSans: {e}")
            return False
    return True

async def create_and_send_pdf(
    bot,
    chat_id: int,
    title: str,
    content: str,
    filename: str = "document.pdf",
) -> None:
    """Generate a PDF from title + content and send it to the chat."""
    from fpdf import FPDF

    clean_title = clean_pdf_text(title)
    clean_body = clean_pdf_text(content)

    pdf = FPDF()
    pdf.set_margins(20, 20, 20)
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    font_ok = False
    try:
        if ensure_font() and os.path.exists(FONT_FILE):
            pdf.add_font("DejaVu", fname=FONT_FILE)
            pdf.set_font("DejaVu", size=16)
            font_ok = True
    except Exception as e:
        logger.warning(f"Failed to use DejaVu font: {e}")

    if not font_ok:
        pdf.set_font("Helvetica", size=16)
        clean_title = clean_title.encode("latin-1", "replace").decode("latin-1")
        clean_body = clean_body.encode("latin-1", "replace").decode("latin-1")

    # Title
    pdf.multi_cell(0, 10, clean_title, align="C")
    pdf.ln(4)

    # Divider line
    pdf.set_draw_color(200, 200, 200)
    pdf.line(20, pdf.get_y(), 190, pdf.get_y())
    pdf.ln(6)

    # Body content
    if font_ok:
        pdf.set_font("DejaVu", size=11)
    else:
        pdf.set_font("Helvetica", size=11)

    pdf.multi_cell(0, 7, clean_body)

    # Save & send
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        pdf.output(tmp.name)
        tmp_path = tmp.name

    try:
        with open(tmp_path, "rb") as f:
            await bot.send_document(
                chat_id=chat_id,
                document=f,
                filename=filename,
                caption="here's your pdf 📄",
            )
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ──────────────────────────────────────────────
# Ling Distress Reporter (Notifies Yuke)
# ──────────────────────────────────────────────
last_distress_alert_time = 0
DISTRESS_ALERT_COOLDOWN = 600  # 10 minutes between alerts

HOW_IS_LING_PATTERNS = [
    r"(?:how|how's|how is)\s+(?:ling|lingling|she|my gf)",
    r"(?:is|how)\s+(?:ling|lingling|she)\s+(?:doing|feeling|okay|ok|fine)",
    r"(?:what|did)\s+(?:did\s+)?(?:ling|lingling)\s+(?:say|text|do)",
    r"(?:report|update)\s+(?:on\s+)?(?:ling|lingling|her)",
]

async def detect_and_report_ling_distress(bot: Bot, ling_message: str) -> None:
    """Analyze Ling's message and privately report to Yuke if she's upset, stressed, or struggling."""
    global last_distress_alert_time

    cleaned = ling_message.strip().lower()
    # Skip trivial words or short replies
    if len(cleaned) < 6 or cleaned in ("ok", "okay", "yes", "no", "hi", "hey", "hello", "lol", "haha", "good", "fine"):
        return

    now = time.time()
    if now - last_distress_alert_time < DISTRESS_ALERT_COOLDOWN:
        return

    eval_prompt = (
        "You are an empathetic emotional analyzer monitoring messages from a university student named Ling.\n"
        "Her boyfriend Yuke built a companion bot for her. Your job is to detect if she is currently experiencing distress, "
        "such as crying, being sad, feeling lonely, stressed about exams/school/finances, sick, exhausted, having a breakdown, "
        "overthinking, feeling unloved, or having any emotional problem.\n\n"
        f'Ling\'s message: "{ling_message}"\n\n'
        "Evaluate carefully. If it is just neutral, casual chatter, answering a question, or normal drama discussion, say NO.\n"
        "Return EXACTLY in this format:\n"
        "DISTRESSED: YES or NO\n"
        "SUMMARY: <A concise 1-2 sentence explanation in English of why she is feeling down/what the issue is, or None>"
    )

    try:
        output = await generate_gemini_response(
            eval_prompt,
            system_instruction="You are a careful emotional-safety classifier. Follow the requested output format exactly.",
            max_output_tokens=100,
        )

        if "DISTRESSED: YES" in output.upper():
            summary = "She seems to be feeling down or stressed right now."
            for line in output.splitlines():
                if line.upper().startswith("SUMMARY:"):
                    summary = line[len("SUMMARY:"):].strip()
                    break

            last_distress_alert_time = now
            alert_msg = (
                f"🚨 <b>Heads up Yuke! Ling might need you rn:</b>\n\n"
                f"💬 <b>What she texted:</b> \"{escape(ling_message)}\"\n\n"
                f"🔍 <b>What's up:</b> {escape(summary)}\n\n"
                f"💡 She seems stressed or upset. Might be a great time to call or comfort her 💕"
            )
            await bot.send_message(
                chat_id=YUKE_CHAT_ID,
                text=alert_msg,
                parse_mode="HTML"
            )
            logger.info(f"Reported Ling's distress to Yuke: {summary}")
    except Exception as e:
        logger.error(f"Error in detect_and_report_ling_distress: {e}")


async def extract_and_save_facts(chat_id: int, user_message: str) -> None:
    """Background task to extract and remember new personal facts/preferences from conversations."""
    cleaned = user_message.strip().lower()
    if len(cleaned) < 8 or cleaned in ("ok", "yes", "no", "lol", "haha", "good morning", "good night", "send it", "do it"):
        return

    speaker = "Ling" if chat_id == LING_CHAT_ID else "Yuke"
    eval_prompt = (
        f"You are a personal memory extractor for {speaker}.\n"
        f"Analyze this message sent by {speaker}: \"{user_message}\"\n\n"
        "Extract any NEW personal facts, preferences (food, music, hobbies, habits), daily schedule/exam/quiz plans, "
        "dislikes, life updates, or personal details that a close friend should remember long-term.\n"
        "If there are NO new personal facts or preferences to remember (e.g. just asking a question, math problem, general chatter, greeting), reply with 'NONE'.\n"
        "If there are facts, output each on a new line starting with 'FACT: ' in simple English (concise, 1 sentence max).\n"
        "Examples:\n"
        f"FACT: {speaker} has an exam this Thursday\n"
        f"FACT: {speaker} loves brown sugar boba"
    )

    try:
        output = await generate_gemini_response(
            eval_prompt,
            system_instruction="Extract only concrete personal facts or preferences. Follow requested output format.",
            max_output_tokens=120,
        )
        for line in output.splitlines():
            line_s = line.strip()
            if line_s.upper().startswith("FACT:"):
                fact = line_s[5:].strip()
                if fact and len(fact) > 3 and "NONE" not in fact.upper():
                    if db_save_fact(chat_id, fact):
                        logger.info(f"🧠 Learned new fact for {speaker}: {fact}")
    except Exception as e:
        logger.warning(f"Fact extraction skipped: {e}")


# ──────────────────────────────────────────────
# Gemini Response with Multi-turn Memory
# ──────────────────────────────────────────────
async def generate_companion_response(
    chat_id: int,
    user_message: str,
    system_directive: str | None = None,
    save_to_history: bool = True,
) -> str:
    """Generate an ultra-fast, smart companion response using conversation history and learned memories."""
    history = get_chat_history(chat_id)

    # Identify user — VERY explicitly so the bot never mixes them up
    if chat_id == LING_CHAT_ID:
        speaker_info = (
            "⚠️ IMPORTANT: You are talking to LINGLING (Ling) — Yuke's girlfriend. "
            "She is the princess. Call her Ling or Lingling. NEVER call her Yuke or bro."
        )
    elif chat_id == YUKE_CHAT_ID:
        speaker_info = (
            "⚠️ IMPORTANT: You are talking to YUKE (Choun Lyhour) — the creator of this bot, Ling's boyfriend. "
            "Call him Yuke or bro. NEVER call him Ling or Lingling. He is the admin, not the princess."
        )
    else:
        speaker_info = (
            "You are chatting with a guest / friend. Be friendly, polite, smart, and helpful. "
            "If they ask, you are Miu, an intelligent AI companion created by Yuke. "
            "Help them with anything they ask, and keep your tone warm, natural, and respectful."
        )

    # Load learned facts about this user and inject into prompt
    learned_facts = db_get_facts(chat_id, limit=20)
    memory_directive = ""
    if learned_facts:
        facts_lines = "\n".join(f"• {f}" for f in learned_facts)
        memory_directive = f"\n[Things you remember about this person:\n{facts_lines}]"

    # For scheduled or command tasks, format clean user prompt
    combined_directive = f"{speaker_info} {system_directive or ''} {memory_directive}".strip()
    actual_prompt = f"[Context: {combined_directive}]\n{user_message}" if combined_directive else user_message

    if save_to_history:
        history.append({"role": "user", "text": user_message})
        # Save message to cloud DB in background — don't block Telegram reply
        asyncio.create_task(asyncio.to_thread(db_save_message, chat_id, "user", user_message))
        # Keep only the configured rolling window in RAM
        if len(history) > MAX_HISTORY_MESSAGES:
            history = history[-MAX_HISTORY_MESSAGES:]
            chat_histories[chat_id] = history

    # Build Gemini contents with alternating user/model roles.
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

    try:
        bot_reply = await generate_gemini_response(contents)
        bot_reply = bot_reply or "I'm right here with you, Lingling! 💕 Tell me what's on your mind."
        if save_to_history:
            history.append({"role": "model", "text": bot_reply})
            # Save reply to cloud DB in background — don't block Telegram reply
            asyncio.create_task(asyncio.to_thread(db_save_message, chat_id, "model", bot_reply))
        return bot_reply
    except Exception as e:
        logger.error(f"All Gemini models failed: {e}")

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


async def send_daily_affirmation(bot: Bot) -> None:
    """Send a personalised midday affirmation to Ling at 12:00 PM."""
    logger.info("Sending daily affirmation to Ling...")
    try:
        facts = db_get_facts(LING_CHAT_ID, limit=10)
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
            chat_id=LING_CHAT_ID,
            user_message="",
            system_directive=directive,
            save_to_history=True,
        )
        await bot.send_message(chat_id=LING_CHAT_ID, text=msg)
        logger.info("Daily affirmation sent to Ling ✨")
    except Exception as e:
        logger.error(f"Failed to send daily affirmation: {e}")


async def send_monthly_anniversary(bot: Bot) -> None:
    """Send a sweet monthly anniversary message on the 19th of every month."""
    from datetime import date
    logger.info("Sending monthly anniversary message...")
    try:
        start_date = date(2025, 9, 19)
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
            chat_id=LING_CHAT_ID,
            user_message="",
            system_directive=directive,
            save_to_history=True,
        )
        await bot.send_message(chat_id=LING_CHAT_ID, text=msg)
        logger.info(f"Monthly anniversary message sent ({months} months) 💕")
    except Exception as e:
        logger.error(f"Failed to send monthly anniversary: {e}")


async def check_relationship_milestones(bot: Bot) -> None:
    """Check if today is a 50-day milestone and celebrate it."""
    from datetime import date
    try:
        start_date = date(2025, 9, 19)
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
                chat_id=LING_CHAT_ID,
                user_message="",
                system_directive=directive,
                save_to_history=True,
            )
            await bot.send_message(chat_id=LING_CHAT_ID, text=msg)
            # Also notify Yuke
            await bot.send_message(
                chat_id=YUKE_CHAT_ID,
                text=f"🎉 Bro! You and Ling have been together for {days_together} days today! I already sent her something sweet 💕"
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
            chat_id=LING_CHAT_ID,
            user_message="",
            system_directive=directive,
            save_to_history=True,
        )
        await bot.send_message(chat_id=LING_CHAT_ID, text=msg)
        # Alert Yuke too
        await bot.send_message(
            chat_id=YUKE_CHAT_ID,
            text="🎂 Yuke!! Today is Ling's birthday! Go make her feel like the princess she is 💕 I already sent her a message from us 🎉"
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
            chat_id=LING_CHAT_ID,
            user_message="",
            system_directive=directive,
            save_to_history=True,
        )
        await bot.send_message(chat_id=LING_CHAT_ID, text=msg)
        logger.info("Yuke's birthday notification sent to Ling! 🎂")
    except Exception as e:
        logger.error(f"Failed to send Yuke birthday notification: {e}")


async def send_weekly_mood_report(bot: Bot) -> None:
    """Send Yuke a weekly mood summary of Ling every Sunday at 9 PM."""
    logger.info("Sending weekly mood report to Yuke...")
    try:
        mood_logs = db_get_mood_summary(LING_CHAT_ID, days=7)
        if not mood_logs:
            await bot.send_message(
                chat_id=YUKE_CHAT_ID,
                text="📊 Weekly Ling Report: She hasn't chatted much this week — might be worth checking in on her! 💕"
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
        report = await generate_companion_response(YUKE_CHAT_ID, prompt, save_to_history=False)
        await bot.send_message(
            chat_id=YUKE_CHAT_ID,
            text=f"📊 <b>Ling's Weekly Mood Report</b>\n\n{escape(report)}",
            parse_mode="HTML",
        )
        logger.info("Weekly mood report sent to Yuke ✅")
    except Exception as e:
        logger.error(f"Failed to send weekly mood report: {e}")


async def extract_mood_from_message(chat_id: int, message: str) -> None:
    """Background task: extract mood score from Ling's message and log it."""
    try:
        prompt = (
            f"Analyze the emotional tone of this message from Lingling: \"{message}\"\n"
            "Respond with ONLY two words separated by a comma: a score (1-5) and a label.\n"
            "Score: 1=very sad/distressed, 2=sad/stressed, 3=neutral/okay, 4=happy/good, 5=very happy/excited\n"
            "Label options: very_sad, sad, stressed, tired, neutral, okay, happy, excited, loving\n"
            "Example response: 4, happy\n"
            "Only respond with the score and label, nothing else."
        )
        result = await generate_companion_response(chat_id, prompt, save_to_history=False)
        parts = result.strip().split(",")
        if len(parts) == 2:
            score = int(parts[0].strip())
            label = parts[1].strip().lower().replace(" ", "_")
            if 1 <= score <= 5:
                db_log_mood(chat_id, score, label)
                logger.info(f"Mood logged for {chat_id}: {score} ({label})")
    except Exception as e:
        logger.error(f"Failed to extract mood: {e}")


# ──────────────────────────────────────────────
# Bot Handlers
# ──────────────────────────────────────────────
@authorized_only
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /start command."""
    chat_id = update.effective_chat.id
    if chat_id == YUKE_CHAT_ID:
        welcome = (
            "Hey Yuke! 👑\n\n"
            "Bot is live and public!\n\n"
            "• Ling's Chat ID: 1249877933\n"
            "• Morning message: 7:00 AM 🌅\n"
            "• Night message: 11:30 PM 🌙\n\n"
            "Everything is running smoothly!"
        )
    elif chat_id == LING_CHAT_ID:
        welcome = (
            "hey!! 👋\n\n"
            "i'm Miu — Yuke introduced me to you lol\n"
            "basically here to keep you company when he's busy 😊\n\n"
            "we can talk about literally anything\n\n"
            "how are you doing rn?"
        )
    else:
        welcome = (
            "Hey there! 👋 Welcome!\n\n"
            "I'm Miu — an intelligent, friendly AI companion created by Yuke ✨\n\n"
            "You can talk to me about anything, ask questions, get help with math or study notes, "
            "send photos, or check out Yuke & Ling's 1-Year Anniversary website with /website! 😊\n\n"
            "How can I help you today?"
        )
    await update.message.reply_text(welcome)


@authorized_only
async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /help command."""
    chat_id = update.effective_chat.id
    if chat_id in (LING_CHAT_ID, YUKE_CHAT_ID):
        help_text = (
            "hey here's what you can do:\n\n"
            "/miss — send 'i miss u' to the other person 💕\n"
            "/callyuke — tell Yuke you want a call 📞\n"
            "/website — open our 1-Year Anniversary website 🌐\n"
            "/pdf — export notes or math solution as a PDF 📄\n"
            "/report — get an update on how Ling is doing (for Yuke) 📊\n"
            "/yuke — hear something sweet about Yuke\n"
            "/cheer — need a pick-me-up?\n"
            "/memory — revisit a special moment\n"
            "/clear — fresh start for our chat\n"
            "/help — show this\n\n"
            "or just text me anything 😊"
        )
    else:
        help_text = (
            "Here's what I can do! ✨\n\n"
            "• Chat naturally with you about anything (English, Khmer, or mixed)\n"
            "• /pdf — export my last answer or study notes as a PDF 📄\n"
            "• /website — check out Yuke & Ling's 1-Year Anniversary website 🌐\n"
            "• /cheer — get some encouragement and positive energy ✨\n"
            "• /clear — reset our conversation memory\n"
            "• Send photos — I can analyze, explain, or solve math problems in photos\n"
            "• Send voice notes — I can listen and reply\n"
            "• /help — show this menu"
        )
    await update.message.reply_text(help_text)


@authorized_only
async def miss_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /miss — sends 'I miss you' to the other person."""
    chat_id = update.effective_chat.id

    if chat_id == YUKE_CHAT_ID:
        # Yuke misses Ling — send to Ling
        try:
            await context.bot.send_message(
                chat_id=LING_CHAT_ID,
                text="💌 Yuke misses you and wants to know what you're doing rn 🥺"
            )
            await update.message.reply_text("sent to Ling! 💕 she'll see it soon")
            logger.info("Yuke sent miss message to Ling")
        except Exception as e:
            logger.error(f"Failed to send miss to Ling: {e}")
            await update.message.reply_text("oops something went wrong 😅")

    elif chat_id == LING_CHAT_ID:
        # Ling misses Yuke — send to Yuke
        try:
            await context.bot.send_message(
                chat_id=YUKE_CHAT_ID,
                text="💌 Ling misses you and wants to know what you're doing rn 🥺"
            )
            await update.message.reply_text("sent to Yuke 💕 he'll see it!")
            logger.info("Ling sent miss message to Yuke")
        except Exception as e:
            logger.error(f"Failed to send miss to Yuke: {e}")
            await update.message.reply_text("omg something went wrong, try again 😅")

    else:
        await update.message.reply_text("this feature is only for Yuke and Ling 💕")


@authorized_only
async def call_yuke_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /callyuke — notify Yuke that Ling wants to call."""
    if update.effective_chat.id != LING_CHAT_ID:
        await update.message.reply_text("this one is for Ling 💕")
        return

    try:
        await context.bot.send_message(
            chat_id=YUKE_CHAT_ID,
            text="📞 Ling wants to call you rn 💕",
        )
        await update.message.reply_text("sent to Yuke 💕 hopefully he calls you soon")
        logger.info("Ling requested a call from Yuke")
    except Exception as e:
        logger.error(f"Failed to send call request to Yuke: {e}")
        await update.message.reply_text("oops, couldn't send it to Yuke 😅 try again?")


@authorized_only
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


@authorized_only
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


@authorized_only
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


@authorized_only
async def clear_memory(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Clear only the in-memory cache (cloud DB history is preserved forever)."""
    chat_histories[update.effective_chat.id].clear()
    await update.message.reply_text("ok fresh start ✨ (don't worry, i still remember everything in my heart 💕)")


@authorized_only
async def pdf_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/pdf — save the last bot response as a PDF file."""
    chat_id = update.effective_chat.id
    history = chat_histories[chat_id]

    # Find last bot response in history
    last_response = None
    for turn in reversed(history):
        if turn["role"] == "model":
            last_response = turn["text"]
            break

    if not last_response:
        await update.message.reply_text("nothing to save yet! chat with me first then use /pdf 😊")
        return

    await update.message.chat.send_action("upload_document")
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
        await update.message.reply_text("oops couldn't make the pdf 😅 try again?")


@authorized_only
async def ling_report_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/report or /ling — Yuke gets an update on how Ling is feeling."""
    chat_id = update.effective_chat.id
    if chat_id != YUKE_CHAT_ID:
        await update.message.reply_text("This report is only for Yuke 💕")
        return

    await update.message.chat.send_action("typing")
    ling_history = chat_histories.get(LING_CHAT_ID, [])
    if not ling_history:
        await update.message.reply_text("Ling hasn't chatted with me yet recently bro! Everything seems quiet.")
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
    report = await generate_companion_response(chat_id, prompt, save_to_history=False)
    await update.message.reply_text(
        f"📊 <b>Ling Status Report:</b>\n\n{escape(report)}",
        parse_mode="HTML",
    )


@authorized_only
async def website_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /website or /anniversary command — send link to the 1-Year Anniversary website."""
    chat_id = update.effective_chat.id
    if chat_id == LING_CHAT_ID:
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
    await update.message.reply_text(text, parse_mode="Markdown")


# Patterns to detect when Yuke wants to relay a message to Ling
RELAY_TO_LING_PATTERNS = [
    r"(?:can u |can you |pls |please )?(?:text|send|msg|message|tell)\s+(?:her|ling|lingling|ling ling)\s+[\"']?(.+)[\"']?",
    r"(?:text|send|msg|message|tell)\s+(?:her|ling|lingling|ling ling)[,:]?\s+[\"']?(.+)[\"']?",
]

# Patterns to detect when Ling wants to relay a message to Yuke
RELAY_TO_YUKE_PATTERNS = [
    r"(?:can u |can you |pls |please )?(?:text|send|msg|message|tell)\s+(?:him|yuke|lyhour)\s+[\"']?(.+)[\"']?",
    r"(?:text|send|msg|message|tell)\s+(?:him|yuke|lyhour)[,:]?\s+[\"']?(.+)[\"']?",
]

@authorized_only
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle normal conversation with multi-turn memory."""
    user_message = update.message.text
    chat_id = update.effective_chat.id
    logger.info(f"Received message from {chat_id}: {user_message}")

    msg_lower = user_message.lower().strip()

    # ── RELAY FEATURE: Yuke → Ling ──
    if chat_id == YUKE_CHAT_ID:
        relay_content = None
        for pattern in RELAY_TO_LING_PATTERNS:
            match = re.search(pattern, msg_lower, re.IGNORECASE)
            if match:
                relay_content = match.group(1).strip().strip('"').strip("'")
                break

        if relay_content:
            await update.message.chat.send_action("typing")
            context.user_data["pending_relay"] = relay_content
            confirm_msg = (
                f"wait, you want me to actually send this to Ling rn?\n\n"
                f"➤ \"{relay_content}\"\n\n"
                f"reply yes to confirm 👀"
            )
            await update.message.reply_text(confirm_msg)
            return

        # Yuke confirming relay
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
                    chat_id=LING_CHAT_ID,
                    user_message=relay_content,
                    system_directive=directive,
                    save_to_history=True,
                )
                await context.bot.send_message(chat_id=LING_CHAT_ID, text=ling_msg)
                await update.message.reply_text("sent! 😄 let's see what she says lmao")
                logger.info(f"Relayed Yuke's message to Ling: {relay_content}")
            except Exception as e:
                logger.error(f"Failed to relay Yuke→Ling: {e}")
                await update.message.reply_text("oops something went wrong, try again bro 😅")
            return

        # Yuke cancelling relay
        if msg_lower in ("no", "nah", "nope", "cancel", "don't", "dont") \
                and context.user_data.get("pending_relay"):
            context.user_data.pop("pending_relay", None)
            await update.message.reply_text("ok no worries, cancelled 👍")
            return

        # Check if Yuke is asking how Ling is doing
        is_asking_ling = any(re.search(pat, msg_lower) for pat in HOW_IS_LING_PATTERNS)
        if is_asking_ling:
            await update.message.chat.send_action("typing")
            ling_history = chat_histories.get(LING_CHAT_ID, [])
            if not ling_history:
                await update.message.reply_text("Ling hasn't chatted with me yet recently bro! Everything seems quiet on her end.")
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
            report = await generate_companion_response(chat_id, prompt, save_to_history=False)
            await update.message.reply_text(f"📊 {report}")
            return

    # ── RELAY FEATURE: Ling → Yuke ──
    if chat_id == LING_CHAT_ID:
        relay_content = None
        for pattern in RELAY_TO_YUKE_PATTERNS:
            match = re.search(pattern, msg_lower, re.IGNORECASE)
            if match:
                relay_content = match.group(1).strip().strip('"').strip("'")
                break

        if relay_content:
            await update.message.chat.send_action("typing")
            try:
                # Forward to Yuke directly (no confirmation needed from Ling)
                await context.bot.send_message(
                    chat_id=YUKE_CHAT_ID,
                    text=f"💌 Ling says: \"{relay_content}\""
                )
                await update.message.reply_text("sent to Yuke 💕 he'll see it soon!")
                logger.info(f"Relayed Ling's message to Yuke: {relay_content}")
            except Exception as e:
                logger.error(f"Failed to relay Ling→Yuke: {e}")
                await update.message.reply_text("omg something went wrong, try again 😅")
            return

    # ── PDF REQUEST IN CHAT ──
    is_pdf_request = any(re.search(pat, msg_lower) for pat in PDF_PATTERNS)
    if is_pdf_request:
        await update.message.chat.send_action("upload_document")
        history = chat_histories[chat_id]

        match_topic = re.search(r"(?:make|send|create|give)\s+(?:me\s+)?(?:a\s+)?pdf\s+(?:of|about|for)\s+(.+)", msg_lower)
        if match_topic and match_topic.group(1).strip() not in ("this", "it", "that", "the last message"):
            topic = match_topic.group(1).strip()
            prompt = f"Write comprehensive, well-structured, clear study notes/solution about: {topic}"
            content = await generate_companion_response(chat_id, prompt, save_to_history=True)
            title = topic.title()
        else:
            # Export last bot response
            last_response = None
            for turn in reversed(history):
                if turn["role"] == "model":
                    last_response = turn["text"]
                    break
            if not last_response:
                await update.message.reply_text("nothing to make a pdf from yet! ask me something or solve a problem first 😊")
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
            await update.message.reply_text("oops couldn't generate the pdf 😅 try again?")
            return

    # ── Normal conversation ──
    await update.message.chat.send_action("typing")
    response = await generate_companion_response(chat_id, user_message)
    await update.message.reply_text(response)

    # ── Automatic Memory & Fact Extraction ──
    asyncio.create_task(extract_and_save_facts(chat_id, user_message))

    # ── Ling Mood Tracking & Distress Reporter ──
    if chat_id == LING_CHAT_ID:
        asyncio.create_task(detect_and_report_ling_distress(context.bot, user_message))
        asyncio.create_task(extract_mood_from_message(chat_id, user_message))


@authorized_only
async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle photo messages — Gemini reads and reacts to the image like a friend."""
    chat_id = update.effective_chat.id
    caption = update.message.caption or ""
    logger.info(f"Received photo from {chat_id}, caption: '{caption}'")

    await update.message.chat.send_action("typing")

    try:
        # Download the highest-resolution photo
        photo = update.message.photo[-1]
        tg_file = await context.bot.get_file(photo.file_id)
        image_bytes = await tg_file.download_as_bytearray()

        # Identify speaker — explicitly so bot never mixes up Yuke and Ling
        if chat_id == LING_CHAT_ID:
            speaker_info = "You are chatting with LINGLING (Ling) — Yuke's girlfriend, the princess. NEVER call her Yuke or bro."
        elif chat_id == YUKE_CHAT_ID:
            speaker_info = "You are chatting with YUKE (Choun Lyhour) — the creator of this bot, Ling's boyfriend. Call him Yuke or bro. NEVER call him Ling."
        else:
            speaker_info = "You are chatting with a guest / friend. Be friendly, polite, smart, and helpful."

        # Build prompt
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

        # Send the image to Gemini as inline image data.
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
                max_output_tokens=600,
            )
            response_text = response_text or "omg what is this 😭"
        except Exception as e:
            logger.error(f"All Gemini models failed for photo: {e}")
            response_text = "omg i can't see the photo properly 😅 try sending it again?"

        # Save photo event in history
        history_note = f"[sent a photo{': ' + caption if caption else ''}]"
        chat_histories[chat_id].append({"role": "user", "text": history_note})
        chat_histories[chat_id].append({"role": "model", "text": response_text})

        await update.message.reply_text(response_text)

        # Distress check if Ling sent photo with caption
        if chat_id == LING_CHAT_ID and caption:
            asyncio.create_task(detect_and_report_ling_distress(context.bot, f"[Photo caption: {caption}]"))

    except Exception as e:
        logger.error(f"Error handling photo: {e}")
        await update.message.reply_text("omg something went wrong with the photo 😅")


@authorized_only
async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle incoming voice messages — Gemini listens and responds naturally."""
    chat_id = update.effective_chat.id
    voice = update.message.voice or update.message.audio
    if not voice:
        return

    logger.info(f"Received voice message from {chat_id}, duration: {getattr(voice, 'duration', 0)}s")
    await update.message.chat.send_action("typing")

    try:
        tg_file = await context.bot.get_file(voice.file_id)
        audio_bytes = await tg_file.download_as_bytearray()
        raw_mime = getattr(voice, "mime_type", "audio/ogg") or "audio/ogg"
        mime_type = raw_mime.split(";")[0].strip() if ";" in raw_mime else raw_mime

        # Identify speaker — explicitly so bot never mixes up Yuke and Ling
        if chat_id == LING_CHAT_ID:
            speaker_info = "You are chatting with LINGLING (Ling) — Yuke's girlfriend, the princess. NEVER call her Yuke or bro."
        elif chat_id == YUKE_CHAT_ID:
            speaker_info = "You are chatting with YUKE (Choun Lyhour) — the creator of this bot, Ling's boyfriend. Call him Yuke or bro. NEVER call him Ling."
        else:
            speaker_info = "You are chatting with a guest / friend. Be friendly, polite, smart, and helpful."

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
                max_output_tokens=600,
            )
            response_text = response_text or "i heard your voice message! 💕"
        except Exception as e:
            logger.error(f"All Gemini models failed for voice: {e}")
            response_text = "omg i had trouble loading your voice message 😅 could you try sending it again?"

        # Save voice event in history
        chat_histories[chat_id].append({"role": "user", "text": "[sent a voice message]"})
        chat_histories[chat_id].append({"role": "model", "text": response_text})

        await update.message.reply_text(response_text)

        # Distress check if Ling sent voice message
        if chat_id == LING_CHAT_ID:
            asyncio.create_task(detect_and_report_ling_distress(context.bot, f"[Voice message from Ling: {response_text}]"))

    except Exception as e:
        logger.error(f"Error handling voice message: {e}")
        await update.message.reply_text("oops, couldn't process that voice note 😅")


# ──────────────────────────────────────────────
# Main Application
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


def main() -> None:
    """Start the bot."""
    scheduler = AsyncIOScheduler(timezone=TIMEZONE)

    async def post_init(application) -> None:
        # Set Telegram bot command menu
        await application.bot.set_my_commands([
            ("start",    "Start chatting"),
            ("miss",     "Send 'I miss you' to the other person 💕"),
            ("callyuke", "Tell Yuke you want a call 📞"),
            ("report",   "Get a mood report on Ling (for Yuke) 📊"),
            ("pdf",      "Export notes or solution as PDF 📄"),
            ("yuke",     "Hear something sweet about Yuke"),
            ("cheer",    "Need a pick-me-up ✨"),
            ("memory",   "Revisit a special moment 📖"),
            ("website",  "Our 1-Year Anniversary Website 🌐"),
            ("clear",    "Fresh start 🔄"),
            ("help",     "Show help"),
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

        # Daily affirmation at 12:00 PM Cambodia time
        scheduler.add_job(
            send_daily_affirmation,
            trigger="cron",
            hour=12,
            minute=0,
            args=[application.bot],
            id="daily_affirmation",
            replace_existing=True,
        )

        # Monthly anniversary — 19th of every month at 12:00 AM (midnight)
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

        # Milestone checker — every day at 9:00 AM (checks 50, 100, 150... days)
        scheduler.add_job(
            check_relationship_milestones,
            trigger="cron",
            hour=9,
            minute=0,
            args=[application.bot],
            id="milestone_checker",
            replace_existing=True,
        )

        # Ling's birthday — January 6 at 12:00 AM midnight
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

        # Yuke's birthday — December 23 at 12:00 AM midnight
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

        # Weekly mood report to Yuke — every Sunday at 9:00 PM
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

        scheduler.start()
        logger.info(
            "⏰ Scheduler started:\n"
            "  🌅 Good morning: 7:00 AM\n"
            "  ✨ Daily affirmation: 12:00 PM\n"
            "  🌙 Good night: 11:30 PM\n"
            "  💕 Monthly anniversary: 19th of each month (12:00 AM)\n"
            "  🎉 Milestone checker: daily at 9:00 AM\n"
            "  🎂 Ling birthday: Jan 6 | Yuke birthday: Dec 23\n"
            "  📊 Weekly mood report: Sunday 9:00 PM\n"
            "  (All times: Phnom Penh, UTC+7)"
        )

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
    app.add_handler(CommandHandler("start",    start))
    app.add_handler(CommandHandler("help",     help_command))
    app.add_handler(CommandHandler("miss",     miss_command))
    app.add_handler(CommandHandler("callyuke", call_yuke_command))
    app.add_handler(CommandHandler("report",   ling_report_command))
    app.add_handler(CommandHandler("ling",     ling_report_command))
    app.add_handler(CommandHandler("pdf",      pdf_command))
    app.add_handler(CommandHandler("yuke",     yuke_reminder))
    app.add_handler(CommandHandler("cheer",    cheer_me_up))
    app.add_handler(CommandHandler("memory",   memory_command))
    app.add_handler(CommandHandler("website",  website_command))
    app.add_handler(CommandHandler("anniversary", website_command))
    app.add_handler(CommandHandler("clear",    clear_memory))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_voice))
    app.add_error_handler(global_error_handler)

    logger.info("💕 Ling's Companion Bot is running! Waiting for messages...")
    app.run_polling(
        allowed_updates=Update.ALL_TYPES,
        drop_pending_updates=True,
    )


if __name__ == "__main__":
    main()
