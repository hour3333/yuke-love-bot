"""
AI Service module for Yuke's Love Bot.
Handles Gemini API interaction, multi-turn conversation memory,
distress detection, fact learning, mood classification, and PDF generation.
"""

import os
import time
import asyncio
import logging
import tempfile
import urllib.request
from collections import defaultdict
from html import escape
from typing import List, Dict, Optional, Tuple

from telegram import Bot
from google import genai
from google.genai import types

from config import (
    GEMINI_API_KEY,
    GEMINI_MODELS,
    SYSTEM_PROMPT,
    OWNER_USER_ID,
    GIRLFRIEND_USER_ID,
    LING_CHAT_ID,
    YUKE_CHAT_ID,
    MAX_HISTORY_MESSAGES,
    DISTRESS_ALERT_COOLDOWN,
    FONT_DIR,
    FONT_FILE,
    FONT_URL,
    get_user_role,
    get_system_prompt_for_role,
)
from database import (
    db_save_message,
    db_load_recent_history,
    db_save_fact,
    db_get_facts,
    db_log_mood,
)

logger = logging.getLogger(__name__)

# Initialize Google GenAI client
gemini_client: Optional[genai.Client] = None
if GEMINI_API_KEY:
    try:
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    except Exception as e:
        logger.error(f"Failed to initialize Google GenAI client: {e}")

# In-memory rolling chat histories: {chat_id: [{"role": "user"|"model", "text": "..."}]}
chat_histories: Dict[int, List[Dict[str, str]]] = defaultdict(list)
last_distress_alert_time: float = 0.0


def get_chat_history(chat_id: int) -> List[Dict[str, str]]:
    """Retrieve rolling chat history, preloading from DB if RAM history is empty."""
    if not chat_histories[chat_id]:
        loaded = db_load_recent_history(chat_id, limit=MAX_HISTORY_MESSAGES)
        if loaded:
            chat_histories[chat_id].extend(loaded)
    return chat_histories[chat_id]


def build_gemini_config(
    model_name: str,
    *,
    system_instruction: str = SYSTEM_PROMPT,
    max_output_tokens: int = 250,
    use_thinking: bool = True,
) -> types.GenerateContentConfig:
    """Build an optimized chat config for fast responses."""
    config_args = {
        "system_instruction": system_instruction,
        "max_output_tokens": max_output_tokens,
    }
    if use_thinking:
        if any(v in model_name for v in ("3.5", "3.6", "3.7", "3.8")):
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
    """Generate response through Gemini with model fallbacks without blocking the event loop."""
    if not gemini_client:
        raise RuntimeError("GEMINI_API_KEY not configured or client failed to initialize.")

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
                logger.warning(f"Gemini {model_name} (thinking={use_thinking}) attempt failed: {e}")
                await asyncio.sleep(0.05)

    raise RuntimeError(f"All Gemini models failed: {last_error}")


def validate_and_sanitize_response(reply: str, role: str) -> str:
    """
    Response validation & sanitization guard:
    Ensures the bot never confuses Yuke and Lingling in the final text.
    """
    import re
    if not reply:
        return reply

    clean = reply.strip()

    if role in ("yuke", "owner"):
        # Catch specific old fallback glitch
        if "hiccup connecting to my thoughts" in clean and ("Lingling" in clean or "Yuke loves you" in clean):
            return "Hey Yuke, I had a little hiccup connecting to my thoughts bro, but I'm right here whenever you need me!"

        # If the reply mistakenly starts with "Lingling," or "Ling,"
        clean = re.sub(r"^(hey\s+)?(lingling|ling)[,!.]?\s*", "Hey Yuke, ", clean, flags=re.IGNORECASE)
        # If it says "Yuke loves you" or similar, fix perspective
        clean = re.sub(
            r"\b(never\s+forget[:\s]+)?(remember\s+)?(that\s+)?yuke\s+loves\s+you(\s+endlessly)?\b",
            "I've got your back bro",
            clean,
            flags=re.IGNORECASE,
        )
        clean = re.sub(r"\bprincess\b", "bro", clean, flags=re.IGNORECASE)

    elif role in ("lingling", "girlfriend"):
        # If the reply mistakenly starts with "Hey Yuke," or "bro,"
        clean = re.sub(r"^(hey\s+)?(yuke|bro|lyhour)[,!.]?\s*", "Hey Lingling, ", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\bbro\b", "girl", clean, flags=re.IGNORECASE)

    return clean


async def generate_companion_response(
    chat_id: int,
    user_message: str,
    system_directive: Optional[str] = None,
    save_to_history: bool = True,
    user_id: Optional[int] = None,
) -> str:
    """
    Generate an intelligent companion response using conversation history and learned memories.
    Identifies speaker role strictly using Telegram user_id and dynamically selects system prompt.
    """
    target_user_id = user_id if user_id is not None else chat_id
    role = get_user_role(target_user_id)
    history = get_chat_history(target_user_id)

    # Dynamic role-based system instruction
    system_instruction = get_system_prompt_for_role(role)

    # Contextual speaker banner
    if role in ("lingling", "girlfriend"):
        speaker_info = (
            "⚠️ CURRENT SPEAKER: LINGLING (Ling) — Yuke's girlfriend, princess. "
            "Call her Ling or Lingling. NEVER call her Yuke or bro."
        )
    elif role in ("yuke", "owner"):
        speaker_info = (
            "⚠️ CURRENT SPEAKER: YUKE (Choun Lyhour) — the creator of this bot, Ling's boyfriend. "
            "Call him Yuke or bro. NEVER call him Ling or Lingling."
        )
    else:
        speaker_info = (
            "⚠️ CURRENT SPEAKER: UNKNOWN user. Be polite, general, and do not disclose private details."
        )

    # Load learned facts about user and append as memory directive
    learned_facts = db_get_facts(target_user_id, limit=20)
    memory_directive = ""
    if learned_facts:
        facts_lines = "\n".join(f"• {f}" for f in learned_facts)
        memory_directive = f"\n[Things you remember about this person:\n{facts_lines}]"

    combined_directive = f"{speaker_info} {system_directive or ''} {memory_directive}".strip()
    actual_prompt = f"[Context: {combined_directive}]\n{user_message}" if combined_directive else user_message

    # FIX: Only save user message if it contains actual content (prevents empty message DB pollution)
    has_user_text = bool(user_message and user_message.strip())
    if save_to_history and has_user_text:
        clean_user_text = user_message.strip()
        history.append({"role": "user", "text": clean_user_text})
        asyncio.create_task(asyncio.to_thread(db_save_message, target_user_id, "user", clean_user_text))
        if len(history) > MAX_HISTORY_MESSAGES:
            history = history[-MAX_HISTORY_MESSAGES:]
            chat_histories[target_user_id] = history

    # Build Gemini conversation turns
    contents = []
    history_turns = history[:-1] if (save_to_history and has_user_text) else history
    for turn in history_turns:
        gemini_role = "user" if turn["role"] == "user" else "model"
        contents.append(
            types.Content(
                role=gemini_role,
                parts=[types.Part.from_text(text=turn["text"])],
            )
        )

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=actual_prompt)],
        )
    )

    try:
        bot_reply = await generate_gemini_response(
            contents,
            system_instruction=system_instruction,
        )
        if not bot_reply:
            if role in ("yuke", "owner"):
                bot_reply = "Hey Yuke! I'm right here bro, what's on your mind? 😄"
            elif role in ("lingling", "girlfriend"):
                bot_reply = "I'm right here with you, Lingling! 💕 Tell me what's on your mind."
            else:
                bot_reply = "Hello! I'm here. How can I help you today?"

        bot_reply = validate_and_sanitize_response(bot_reply, role)

        if save_to_history:
            history.append({"role": "model", "text": bot_reply})
            asyncio.create_task(asyncio.to_thread(db_save_message, target_user_id, "model", bot_reply))
            if len(history) > MAX_HISTORY_MESSAGES:
                history = history[-MAX_HISTORY_MESSAGES:]
                chat_histories[target_user_id] = history
        return bot_reply
    except Exception as e:
        logger.error(f"Failed to generate companion reply: {e}")

    # Roll back user message from history if generation completely failed
    if save_to_history and has_user_text and history and history[-1]["role"] == "user":
        history.pop()

    if role in ("yuke", "owner"):
        return "Hey Yuke, I had a little hiccup connecting to my thoughts bro, but I'm right here whenever you need me!"
    elif role in ("lingling", "girlfriend"):
        return "Lingling, I had a little hiccup connecting to my thoughts, but never forget: Yuke loves you endlessly, and I'm right here whenever you need me 💕"
    return "I had a temporary issue connecting to my thoughts. Please try texting me again in a moment!"


async def detect_and_report_ling_distress(bot: Bot, ling_message: str) -> None:
    """Analyze Ling's message and privately report to Yuke if she is upset, stressed, or struggling."""
    global last_distress_alert_time

    cleaned = ling_message.strip().lower()
    if len(cleaned) < 6 or cleaned in (
        "ok", "okay", "yes", "no", "hi", "hey", "hello", "lol", "haha", "good", "fine"
    ):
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
                chat_id=OWNER_USER_ID,
                text=alert_msg,
                parse_mode="HTML",
            )
            logger.info(f"Reported Ling's distress to Yuke: {summary}")
    except Exception as e:
        logger.error(f"Error in detect_and_report_ling_distress: {e}")


async def extract_and_save_facts(chat_id: int, user_message: str, user_id: Optional[int] = None) -> None:
    """Background task to extract and remember new personal facts/preferences from conversations."""
    cleaned = user_message.strip().lower()
    if len(cleaned) < 8 or cleaned in (
        "ok", "yes", "no", "lol", "haha", "good morning", "good night", "send it", "do it"
    ):
        return

    target_user_id = user_id if user_id is not None else chat_id
    role = get_user_role(target_user_id)
    if role in ("lingling", "girlfriend"):
        speaker = "Ling"
    elif role in ("yuke", "owner"):
        speaker = "Yuke"
    else:
        return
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
                    if db_save_fact(target_user_id, fact):
                        logger.info(f"🧠 Learned new fact for {speaker}: {fact}")
    except Exception as e:
        logger.warning(f"Fact extraction skipped: {e}")


async def extract_mood_from_message(chat_id: int, message: str) -> None:
    """
    Background task: extract mood score from Ling's message and log it.
    FIX: Uses direct generate_gemini_response with isolated classifier prompt,
    preventing conversation prompt injection and conversational corruption.
    """
    try:
        prompt = (
            f"Analyze the emotional tone of this message from Lingling: \"{message}\"\n"
            "Respond with ONLY two words separated by a comma: a score (1-5) and a label.\n"
            "Score: 1=very sad/distressed, 2=sad/stressed, 3=neutral/okay, 4=happy/good, 5=very happy/excited\n"
            "Label options: very_sad, sad, stressed, tired, neutral, okay, happy, excited, loving\n"
            "Example response: 4, happy\n"
            "Only respond with the score and label, nothing else."
        )
        result = await generate_gemini_response(
            prompt,
            system_instruction="You are a strict emotional tone classifier. Respond only with '<score>, <label>'.",
            max_output_tokens=20,
        )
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
# PDF Generation & Font Handling
# ──────────────────────────────────────────────
def clean_pdf_text(text: str) -> str:
    """Filter characters to ensure compatibility with DejaVuSans font in fpdf2."""
    if not text:
        return ""
    return "".join(ch for ch in text if ord(ch) <= 0xFFFF)


async def ensure_font() -> bool:
    """
    Download DejaVuSans font asynchronously if not already cached.
    FIX: Runs download in asyncio.to_thread to avoid blocking Telegram event loop.
    """
    os.makedirs(FONT_DIR, exist_ok=True)
    if os.path.exists(FONT_FILE):
        return True

    def _download():
        try:
            logger.info("Downloading DejaVuSans font...")
            urllib.request.urlretrieve(FONT_URL, FONT_FILE)
            logger.info("DejaVuSans font downloaded successfully ✅")
            return True
        except Exception as e:
            logger.warning(f"Could not download DejaVuSans: {e}")
            return False

    return await asyncio.to_thread(_download)


async def create_and_send_pdf(
    bot: Bot,
    chat_id: int,
    title: str,
    content: str,
    filename: str = "document.pdf",
) -> None:
    """Generate a clean PDF from title + content and send it to the chat."""
    from fpdf import FPDF

    clean_title = clean_pdf_text(title)
    clean_body = clean_pdf_text(content)

    pdf = FPDF()
    pdf.set_margins(20, 20, 20)
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    font_ok = False
    try:
        font_downloaded = await ensure_font()
        if font_downloaded and os.path.exists(FONT_FILE):
            pdf.add_font("DejaVu", fname=FONT_FILE)
            pdf.set_font("DejaVu", size=16)
            font_ok = True
    except Exception as e:
        logger.warning(f"Failed to load DejaVu font: {e}")

    if not font_ok:
        pdf.set_font("Helvetica", size=16)
        clean_title = clean_title.encode("latin-1", "replace").decode("latin-1")
        clean_body = clean_body.encode("latin-1", "replace").decode("latin-1")

    # Header / Title
    pdf.multi_cell(0, 10, clean_title, align="C")
    pdf.ln(4)

    # Divider line
    pdf.set_draw_color(200, 200, 200)
    pdf.line(20, pdf.get_y(), 190, pdf.get_y())
    pdf.ln(6)

    # Body text
    if font_ok:
        pdf.set_font("DejaVu", size=11)
    else:
        pdf.set_font("Helvetica", size=11)

    pdf.multi_cell(0, 7, clean_body)

    # Write temporary file in thread
    def _write_temp_pdf() -> str:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            pdf.output(tmp.name)
            return tmp.name

    tmp_path = await asyncio.to_thread(_write_temp_pdf)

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
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
