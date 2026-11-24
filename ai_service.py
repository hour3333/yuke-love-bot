"""
AI Service module for Yuke's Love Bot.
Handles Gemini API interaction, multi-turn conversation memory,
distress detection, fact learning, mood classification, and PDF generation.
"""

import os
import re
import json
import time
import asyncio
import logging
import tempfile
import urllib.request
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from collections import defaultdict
from html import escape
from typing import List, Dict, Optional, Tuple, Any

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
    get_cambodia_date,
    format_cambodia_time,
    RELAY_TO_LING_PATTERNS,
)
from database import (
    db_save_message,
    db_load_recent_history,
    db_save_fact,
    db_get_facts,
    db_log_mood,
    db_save_memory_item,
    db_get_memories_for_user,
    db_search_messages_by_date,
    db_search_messages_by_keyword,
    db_get_recent_messages_with_dates,
    db_save_or_update_summary,
    db_get_recent_summaries,
    db_save_user_profile,
    db_get_user_profile,
    db_save_embedding,
    db_get_embeddings_for_user,
    db_search_similar_messages,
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

# Per-user rate limiter: suppress background-task fan-out on rapid-fire messages (< 0.5 s apart)
_user_last_msg_time: Dict[int, float] = {}
_RATE_LIMIT_WINDOW: float = 0.5  # seconds

# Global quota pause: if a 429 rate limit is detected, pause background tasks
_quota_exhausted_until: float = 0.0


def extract_text_from_response(response: Any) -> str:
    """
    Safely extract generated text from Gemini response, ignoring thought parts.
    Prevents TypeError: 'NoneType' object is not subscriptable when content.parts is None or thinking-only.
    """
    if not response or not getattr(response, "candidates", None):
        return ""
    candidates = response.candidates
    if not candidates:
        return ""
    candidate = candidates[0]
    if not candidate.content or not candidate.content.parts:
        return ""
    text_parts = []
    for part in candidate.content.parts:
        # Skip thoughts so internal reasoning is never shown in conversation
        if getattr(part, "thought", False):
            continue
        text_val = getattr(part, "text", None)
        if text_val:
            text_parts.append(text_val)
    return "".join(text_parts).strip()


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
    max_output_tokens: int = 2048,
    thinking_level: str = "low",
    use_thinking: bool = True,
) -> types.GenerateContentConfig:
    """Build an optimized chat config with reasoning capabilities without token starvation."""
    config_args = {
        "system_instruction": system_instruction,
        "max_output_tokens": max_output_tokens,
    }
    # For models supporting thinking_config, configure appropriate level
    if any(v in model_name for v in ("3.5", "3.6", "3.7", "3.8")):
        lvl = thinking_level.lower() if use_thinking else "minimal"
        config_args["thinking_config"] = types.ThinkingConfig(thinking_level=lvl)
    elif "2.5" in model_name:
        budget = 1024 if use_thinking else 0
        config_args["thinking_config"] = types.ThinkingConfig(thinking_budget=budget)
    return types.GenerateContentConfig(**config_args)


async def generate_gemini_response(
    contents,
    *,
    system_instruction: str = SYSTEM_PROMPT,
    max_output_tokens: int = 2048,
    thinking_level: str = "low",
) -> str:
    """
    Generate response through Gemini with model fallbacks without blocking the event loop.

    Optimized fallback strategy:
    - Safe text extraction prevents 'NoneType' subscript errors on empty or thinking-only parts.
    - On 404 / model-not-found errors: immediately move to the next model.
    - On 429 / RESOURCE_EXHAUSTED: pause background tasks and retry with backoff.
    - Logs wall time for each successful call.
    """
    global _quota_exhausted_until
    if not gemini_client:
        raise RuntimeError("GEMINI_API_KEY not configured or client failed to initialize.")

    last_error = None
    for model_name in GEMINI_MODELS:
        for use_thinking in (True, False):
            try:
                _t0 = time.monotonic()
                response = await asyncio.to_thread(
                    gemini_client.models.generate_content,
                    model=model_name,
                    contents=contents,
                    config=build_gemini_config(
                        model_name,
                        system_instruction=system_instruction,
                        max_output_tokens=max_output_tokens,
                        thinking_level=thinking_level,
                        use_thinking=use_thinking,
                    ),
                )
                extracted_text = extract_text_from_response(response)
                if extracted_text:
                    _elapsed = time.monotonic() - _t0
                    logger.info(f"⏱ Gemini {model_name} (thinking={use_thinking}) responded in {_elapsed:.2f}s")
                    return extracted_text
            except Exception as e:
                last_error = e
                err_str = str(e).lower()
                is_model_not_found = "404" in err_str or "not found" in err_str or "does not exist" in err_str or "no longer available" in err_str
                is_quota = "429" in err_str or "quota" in err_str or "resource_exhausted" in err_str
                logger.warning(f"Gemini {model_name} (thinking={use_thinking}) attempt failed: {e}")

                if is_quota:
                    _quota_exhausted_until = time.monotonic() + 30.0  # Pause background tasks for 30s
                    await asyncio.sleep(0.5)
                    break  # Skip to next model

                if is_model_not_found:
                    # Model unavailable — skip retry, go to next model
                    break

                await asyncio.sleep(0.1)

    raise RuntimeError(f"All Gemini models failed: {last_error}")


async def get_embedding(text: str) -> List[float]:
    """Generate vector embedding for text using gemini-embedding-001 (256-dim)."""
    if not gemini_client or not text or not text.strip():
        return []
    try:
        res = await asyncio.to_thread(
            gemini_client.models.embed_content,
            model="gemini-embedding-001",
            contents=text.strip(),
            config=types.EmbedContentConfig(output_dimensionality=256),
        )
        if hasattr(res, "embedding") and res.embedding and res.embedding.values:
            return list(res.embedding.values)
        if hasattr(res, "embeddings") and res.embeddings and res.embeddings[0].values:
            return list(res.embeddings[0].values)
    except Exception as e:
        logger.debug(f"Failed to generate embedding: {e}")
    return []


async def semantic_search_history(user_id: int, query: str, top_k: int = 6) -> List[Dict[str, Any]]:
    """Perform vector similarity search over historical messages and memories."""
    if not query or len(query.strip()) < 4:
        return []
    query_vec = await get_embedding(query)
    if not query_vec:
        return []
    return db_search_similar_messages(user_id, query_vec, top_k=top_k, threshold=0.45)


async def embed_and_save_message_async(user_id: int, text: str, message_id: Optional[int] = None) -> None:
    """Background task: generate and persist vector embedding for a conversation message."""
    if not text or len(text.strip()) < 8:
        return
    try:
        vec = await get_embedding(text)
        if vec:
            db_save_embedding(user_id, text, vec, message_id=message_id)
    except Exception as e:
        logger.debug(f"Failed to embed message: {e}")





def validate_and_sanitize_response(reply: str, role: str) -> str:
    """
    Response validation & sanitization guard:
    Ensures the bot never confuses Yuke and Lingling in the final text.
    """
    if not reply:
        return reply

    clean = reply.strip()

    if role in ("yuke", "owner"):
        # Catch specific old fallback glitch
        if "hiccup connecting to my thoughts" in clean and ("Lingling" in clean or "Yuke loves you" in clean):
            return "Hey Yuke, I had a little hiccup connecting to my thoughts bro, but I'm right here whenever you need me!"

        # If the reply mistakenly starts with a greeting addressing Lingling
        clean = re.sub(r"^(?:hey\s+(?:lingling|ling)\b|(?:lingling|ling)\s*[,!:])\s*", "Hey Yuke, ", clean, flags=re.IGNORECASE)
        # If it says "Yuke loves you" or similar, fix perspective
        clean = re.sub(
            r"\b(never\s+forget[:\s]+)?(remember\s+)?(that\s+)?yuke\s+loves\s+you(\s+endlessly)?\b",
            "I've got your back bro",
            clean,
            flags=re.IGNORECASE,
        )
        clean = re.sub(r"\bprincess\b", "bro", clean, flags=re.IGNORECASE)

    elif role in ("lingling", "girlfriend"):
        # If the reply mistakenly starts with a greeting addressing Yuke
        clean = re.sub(r"^(?:hey\s+(?:yuke|bro|lyhour)\b|(?:yuke|bro|lyhour)\s*[,!:])\s*", "Hey Lingling, ", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\bbro\b", "girl", clean, flags=re.IGNORECASE)

    return clean


async def generate_companion_response(
    chat_id: int,
    user_message: str,
    system_directive: Optional[str] = None,
    save_to_history: bool = True,
    user_id: Optional[int] = None,
    message_id: Optional[int] = None,
) -> str:
    """
    Generate an intelligent companion response using conversation history and learned memories.
    Identifies speaker role strictly using Telegram user_id and dynamically selects system prompt.
    """
    _t_start = time.monotonic()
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

    # ── Load memory context: fetch facts, memories, summaries, profile & semantic matches CONCURRENTLY ──
    _t_mem = time.monotonic()
    try:
        fetch_tasks = [
            asyncio.to_thread(db_get_facts, target_user_id, 15),
            asyncio.to_thread(db_get_memories_for_user, target_user_id, limit=8),
            asyncio.to_thread(db_get_recent_summaries, target_user_id, limit=3),
            asyncio.to_thread(db_get_user_profile, target_user_id),
        ]
        if len(user_message.strip()) > 8:
            fetch_tasks.append(semantic_search_history(target_user_id, user_message, top_k=4))
        else:
            fetch_tasks.append(asyncio.sleep(0, result=[]))

        results = await asyncio.gather(*fetch_tasks, return_exceptions=True)
        for _r in results:
            if isinstance(_r, Exception):
                logger.warning(f"Memory context fetch component failed: {_r}")
        learned_facts = results[0] if isinstance(results[0], list) else []
        recent_memories = results[1] if isinstance(results[1], list) else []
        recent_summaries = results[2] if isinstance(results[2], list) else []
        user_profile = results[3] if isinstance(results[3], dict) else {}
        semantic_matches = results[4] if isinstance(results[4], list) else []
    except Exception as _mem_err:
        logger.warning(f"Memory context fetch failed (non-fatal): {_mem_err}")
        learned_facts, recent_memories, recent_summaries, user_profile, semantic_matches = [], [], [], {}, []
    logger.debug(f"⏱ Memory context loaded in {time.monotonic() - _t_mem:.3f}s (parallel)")

    memory_sections = []
    # User Profile synthesis
    if user_profile and any(user_profile.get(k) for k in ("personality_traits", "favorite_things", "ongoing_topics", "recurring_concerns")):
        prof_lines = []
        if user_profile.get("favorite_things"):
            prof_lines.append(f"Favorites: {', '.join(user_profile['favorite_things'][:6])}")
        if user_profile.get("ongoing_topics"):
            prof_lines.append(f"Active topics/classes: {', '.join(user_profile['ongoing_topics'][:5])}")
        if user_profile.get("recurring_concerns"):
            prof_lines.append(f"Current worries/stressors: {', '.join(user_profile['recurring_concerns'][:4])}")
        if prof_lines:
            memory_sections.append("User Profile Context:\n" + "\n".join(f"• {p}" for p in prof_lines))

    # Relevant past conversation context retrieved semantically
    if semantic_matches:
        sem_lines = "\n".join(f"• \"{m['text']}\"" for m in semantic_matches)
        memory_sections.append(f"Related past conversation context:\n{sem_lines}")

    if learned_facts:
        facts_lines = "\n".join(f"• {f}" for f in learned_facts)
        memory_sections.append(f"Things you remember about this person:\n{facts_lines}")
    if recent_memories:
        mem_lines = "\n".join(f"• [{m.get('memory_type')}] {m.get('content')}" for m in recent_memories)
        memory_sections.append(f"Recent topics/plans/questions from their messages:\n{mem_lines}")
    if recent_summaries:
        sum_lines = "\n".join(f"• {s.get('date_str')}: {s.get('summary')}" for s in recent_summaries)
        memory_sections.append(f"Past days conversation summaries:\n{sum_lines}")

    memory_directive = ""
    if memory_sections:
        memory_directive = "\n[" + "\n\n".join(memory_sections) + "]"

    combined_directive = f"{speaker_info} {system_directive or ''} {memory_directive}".strip()
    actual_prompt = f"[Context: {combined_directive}]\n{user_message}" if combined_directive else user_message

    # FIX: Only save user message if it contains actual content (prevents empty message DB pollution)
    has_user_text = bool(user_message and user_message.strip())
    if save_to_history and has_user_text:
        clean_user_text = user_message.strip()
        history.append({"role": "user", "text": clean_user_text})
        asyncio.create_task(
            asyncio.to_thread(db_save_message, target_user_id, "user", clean_user_text, message_id=message_id)
        )
        # Background task: embed message for future semantic matching
        asyncio.create_task(embed_and_save_message_async(target_user_id, clean_user_text, message_id=message_id))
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
            max_output_tokens=2048,
            thinking_level="low",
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
        logger.info(f"⏱ generate_companion_response total: {time.monotonic() - _t_start:.2f}s")
        return bot_reply
    except Exception as e:
        logger.error(f"Failed to generate companion reply: {e}")
        # Roll back user message from history if generation completely failed
        if save_to_history and has_user_text and history and history[-1]["role"] == "user":
            history.pop()

        err_msg = str(e).lower()
        if role in ("yuke", "owner"):
            if "429" in err_msg or "quota" in err_msg or "resource_exhausted" in err_msg:
                return "Hey Yuke, the Gemini API is temporarily rate-limited right now bro. Give me about 10 seconds and message me again!"
            elif "503" in err_msg or "high demand" in err_msg or "unavailable" in err_msg:
                return "Hey Yuke, Google's AI servers are under high demand right now bro. Give me just a moment!"
            return "Hey Yuke, I had a little hiccup connecting to my thoughts bro, but I'm right here whenever you need me!"
        elif role in ("lingling", "girlfriend"):
            return "Lingling, I had a little hiccup connecting to my thoughts, but never forget: Yuke loves you endlessly, and I'm right here whenever you need me 💕"
        return "I had a temporary issue connecting to my thoughts. Please try texting me again in a moment!"


async def analyze_ling_message_holistically(ling_message: str, user_id: int, bot: Bot) -> None:
    """
    Unified Deep Message Analysis:
    Combines emotional classification, distress detection, fact extraction,
    structured memory recording, and user profiling into a single intelligent pass.
    Prevents API quota starvation and analyzes messages in full holistic context.
    """
    global last_distress_alert_time, _quota_exhausted_until

    if time.monotonic() < _quota_exhausted_until:
        return

    cleaned = ling_message.strip()
    if len(cleaned) < 8 or cleaned.lower() in (
        "ok", "okay", "yes", "no", "hi", "hey", "hello", "lol", "haha", "kk", "good", "fine", "bye", "gn", "gm"
    ):
        return

    # Check distress cooldown
    now = time.time()
    can_alert_distress = (now - last_distress_alert_time) >= DISTRESS_ALERT_COOLDOWN

    prompt = f"""You are an empathetic, emotionally intelligent analyzer for Lingling (girlfriend of Yuke).
Analyze her latest message in full context:
Message: "{ling_message}"

Perform a complete psychological and contextual evaluation across these dimensions:
1. emotional_state:
   - score: 1 to 5 (1=very sad/distressed, 2=sad/stressed, 3=neutral/okay, 4=happy/good, 5=very happy/loving)
   - label: very_sad, sad, stressed, tired, neutral, okay, happy, excited, loving
   - implicit_tone: concise description of unspoken feelings or underlying subtext
2. distress:
   - is_distressed: true if she is crying, sad, overwhelmed, feeling sick, having breakdown, or needs Yuke's comfort; false otherwise
   - summary: concise 1-2 sentence explanation of why she is feeling down/what the issue is, or null
3. facts: list of NEW concrete personal facts, food/drink preferences, study habits, or personal details (empty list if none)
4. memories: list of concrete items directly stated:
   - type: one of "topic", "detail", "question", "request", "plan", "problem"
   - content: short objective description of what she directly stated
5. profile_updates:
   - favorite_things: any new favorite foods, hobbies, items
   - ongoing_topics: active classes, projects, activities
   - recurring_concerns: worries or stressors

STRICT GROUNDING: Do not invent facts or assume feelings not expressed.
Output strictly valid JSON with this exact structure:
{{
  "emotional_state": {{"score": 4, "label": "happy", "implicit_tone": "excited about finished classes"}},
  "distress": {{"is_distressed": false, "summary": null}},
  "facts": [],
  "memories": [],
  "profile_updates": {{"favorite_things": [], "ongoing_topics": [], "recurring_concerns": []}}
}}"""

    try:
        raw_output = await generate_gemini_response(
            prompt,
            system_instruction="You are a strict contextual analyzer. Respond with valid JSON only.",
            max_output_tokens=2048,
            thinking_level="low",
        )

        # Parse JSON output safely
        json_str = raw_output.strip()
        if "```json" in json_str:
            json_str = json_str.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in json_str:
            json_str = json_str.split("```", 1)[1].split("```", 1)[0].strip()

        try:
            data = json.loads(json_str)
        except (ValueError, TypeError):
            logger.warning("Holistic analysis returned invalid JSON; falling back to distress detector")
            await detect_and_report_ling_distress(bot, ling_message)
            return

        # 1. Log mood
        emo = data.get("emotional_state") or {}
        score = emo.get("score")
        label = emo.get("label")
        if isinstance(score, int) and label and 1 <= score <= 5:
            db_log_mood(user_id, score, str(label).lower().replace(" ", "_"))

        # 2. Check distress & alert Yuke
        distress = data.get("distress") or {}
        if distress.get("is_distressed") and can_alert_distress:
            summary = distress.get("summary") or "She seems to be feeling down or stressed right now."
            last_distress_alert_time = now
            alert_msg = (
                f"🚨 <b>Heads up Yuke! Ling might need you rn:</b>\n\n"
                f"💬 <b>What she texted:</b> \"{escape(ling_message)}\"\n\n"
                f"🔍 <b>What's up:</b> {escape(summary)}\n\n"
                f"💡 She seems stressed or upset. Might be a great time to call or comfort her 💕"
            )
            try:
                await bot.send_message(
                    chat_id=OWNER_USER_ID,
                    text=alert_msg,
                    parse_mode="HTML",
                )
                logger.info(f"Reported Ling's distress to Yuke: {summary}")
            except Exception as send_err:
                logger.warning(f"Failed to send distress alert: {send_err}")

        # 3. Save facts
        for f in data.get("facts") or []:
            if isinstance(f, str) and len(f.strip()) > 3 and "NONE" not in f.upper():
                db_save_fact(user_id, f.strip())

        # 4. Save memories
        today_date = get_cambodia_date()
        for item in data.get("memories") or []:
            if isinstance(item, dict) and item.get("type") and item.get("content"):
                m_type = str(item["type"]).lower()
                m_content = str(item["content"]).strip()
                if m_type in ("topic", "detail", "question", "request", "plan", "problem") and m_content:
                    db_save_memory_item(user_id, m_type, m_content, ling_message, today_date)

        # 5. Update user profile
        prof_updates = data.get("profile_updates") or {}
        if prof_updates and any(prof_updates.values()):
            current_profile = db_get_user_profile(user_id)
            for k in ("favorite_things", "ongoing_topics", "recurring_concerns"):
                new_vals = prof_updates.get(k) or []
                if isinstance(new_vals, str):
                    new_vals = [new_vals]
                new_vals = [v.strip() for v in new_vals if isinstance(v, str) and v.strip()] if isinstance(new_vals, list) else []
                existing = [v for v in (current_profile.get(k) or []) if isinstance(v, str)]
                merged = list(dict.fromkeys(existing + [v for v in new_vals if v and v not in existing]))
                current_profile[k] = merged[-15:]
            db_save_user_profile(user_id, current_profile)

    except Exception as e:
        logger.warning(f"Holistic message analysis skipped or failed: {e}")


async def detect_and_report_ling_distress(bot: Bot, ling_message: str) -> None:
    """Analyze Ling's message and privately report to Yuke if she is upset, stressed, or struggling."""

    global last_distress_alert_time

    # Quota protection: skip background AI check if rate-limited
    if time.monotonic() < _quota_exhausted_until:
        return

    cleaned = ling_message.strip().lower()
    if len(cleaned) < 12 or cleaned in (
        "ok", "okay", "yes", "no", "hi", "hey", "hello", "lol", "haha", "good", "fine",
        "what are u doing rn", "what are you doing", "how are you", "what about me"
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
            max_output_tokens=250,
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
    # Quota protection: skip background AI check if rate-limited
    if time.monotonic() < _quota_exhausted_until:
        return

    cleaned = user_message.strip().lower()
    if len(cleaned) < 15 or cleaned in (
        "ok", "yes", "no", "lol", "haha", "good morning", "good night", "send it", "do it",
        "hi", "hello", "hey", "tf", "what are u doing rn", "what a bout me", "how is going bro"
    ) or cleaned.endswith("?") or cleaned.startswith(("what", "how", "who", "where", "why", "when", "can you", "is it", "are you")):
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
    # Quota protection: skip background AI check if rate-limited
    if time.monotonic() < _quota_exhausted_until:
        return

    cleaned = message.strip().lower()
    if len(cleaned) < 12 or cleaned in (
        "ok", "okay", "yes", "no", "hi", "hey", "hello", "lol", "haha", "kk", "good", "fine", "bye", "gn", "gm"
    ):
        return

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
            max_output_tokens=100,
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
# Automatic Conversation Memory & Query Retrieval
# ──────────────────────────────────────────────
async def analyze_and_store_ling_memory(ling_message: str, user_id: int) -> None:
    """
    Background task: Automatically analyze Lingling's message and update conversation memory.
    Extracts topics, details, questions, requests, plans, and problems.
    Strictly forbids fabrication and feeling assumption.
    """
    # Quota protection: skip background AI check if rate-limited
    if time.monotonic() < _quota_exhausted_until:
        return

    cleaned = ling_message.strip().lower()
    if len(cleaned) < 10 or cleaned in (
        "ok", "okay", "yes", "no", "hi", "hey", "hello", "lol", "haha", "kk", "good", "fine", "bye", "gn", "gm"
    ):
        return

    eval_prompt = (
        "You are an objective conversation analyzer for Lingling's messages.\n"
        f"Message sent by Lingling: \"{ling_message}\"\n\n"
        "Extract any concrete items directly stated in her message under these categories:\n"
        "- topic: The main topic or activity discussed\n"
        "- detail: Important facts or details she directly stated\n"
        "- question: Specific questions she asked\n"
        "- request: Specific requests or favors she asked for\n"
        "- plan: Upcoming plans, schedules, or events she mentioned\n"
        "- problem: Direct problems, difficulties, or worries she explicitly mentioned\n\n"
        "STRICT GROUNDING RULES:\n"
        "1. DO NOT invent information or assume feelings that are not expressed in her messages.\n"
        "2. Only extract information directly stated or clearly implied by her words.\n"
        "3. If there is no meaningful information or it is just casual chatter, reply with 'NONE'.\n"
        "4. Return each item on a separate line in the format:\n"
        "CATEGORY: <topic|detail|question|request|plan|problem> | CONTENT: <short objective statement>\n\n"
        "Examples:\n"
        "CATEGORY: plan | CONTENT: Has an accounting quiz on Thursday afternoon\n"
        "CATEGORY: request | CONTENT: Asked for help reviewing her assignment\n"
        "CATEGORY: problem | CONTENT: Mentioned feeling exhausted from working late"
    )

    try:
        output = await generate_gemini_response(
            eval_prompt,
            system_instruction="Extract only concrete, directly stated facts and statements. No assumptions or fabrications.",
            max_output_tokens=300,
        )

        saved_any = False
        today_date = get_cambodia_date()
        for line in output.splitlines():
            line_str = line.strip()
            if "CATEGORY:" in line_str and "CONTENT:" in line_str:
                parts = line_str.split("|", 1)
                cat_part = parts[0].replace("CATEGORY:", "").strip().lower()
                content_part = parts[1].replace("CONTENT:", "").strip()
                if cat_part in ("topic", "detail", "question", "request", "plan", "problem") and content_part and content_part.upper() != "NONE":
                    db_save_memory_item(
                        user_id=user_id,
                        memory_type=cat_part,
                        content=content_part,
                        original_text=ling_message,
                        date_str=today_date,
                    )
                    saved_any = True
                    logger.info(f"🧠 Saved memory for Ling [{cat_part}]: {content_part}")

        # Update daily conversation summary if we have today's messages
        today_msgs = db_search_messages_by_date(user_id, today_date)
        ling_texts = [m["text"] for m in today_msgs if m.get("role") == "user"]
        if len(ling_texts) >= 2 and (saved_any or len(ling_texts) % 3 == 0):
            joined_msgs = "\n".join(f"- {t}" for t in ling_texts[-10:])
            summary_prompt = (
                "You are an objective summarizer. Create a 1-2 sentence factual summary of what Lingling discussed today, "
                "based ONLY on her messages below. Do NOT assume feelings or invent details.\n\n"
                f"Lingling's messages today:\n{joined_msgs}\n\n"
                "Format your response as:\n"
                "SUMMARY: <1-2 concise factual sentences>\n"
                "TOPICS: <comma-separated key topics>"
            )
            summary_res = await generate_gemini_response(
                summary_prompt,
                system_instruction="Factual summary only. Zero fabrication.",
                max_output_tokens=120,
            )
            s_text = ""
            s_topics = ""
            for s_line in summary_res.splitlines():
                if s_line.upper().startswith("SUMMARY:"):
                    s_text = s_line[8:].strip()
                elif s_line.upper().startswith("TOPICS:"):
                    s_topics = s_line[7:].strip()
            if s_text:
                db_save_or_update_summary(user_id, today_date, s_text, s_topics)
                logger.info(f"📝 Updated daily summary for Ling ({today_date}): {s_text}")

    except Exception as e:
        logger.warning(f"Ling memory extraction error: {e}")


def is_query_about_ling(user_message: str) -> bool:
    """
    Detect if Yuke is asking a natural question about Lingling's messages,
    conversation topics, questions, requests, plans, or problems.
    Does NOT require slash commands.
    """
    if not user_message:
        return False
    msg = user_message.lower().strip()

    # Exclude relay triggers where Yuke wants to send a message to Ling
    for pat in RELAY_TO_LING_PATTERNS:
        if re.search(pat, msg, re.IGNORECASE):
            return False

    ling_pattern = r"(?:lingling|ling|she|her)"

    query_patterns = [
        # "what did/was/has ling/she say/said/talk/talking/mention/ask/text/discuss..."
        rf"what\s+(?:did|was|has|is)\s+{ling_pattern}\s+(?:say|said|talking|talk|mention|asking|ask|text|message|tell|discuss)",
        # "what was she/ling talking about / doing / up to"
        rf"what\s+was\s+{ling_pattern}\s+(?:talking\s+about|doing|up\s+to)",
        # "what did she/ling ask"
        rf"what\s+did\s+{ling_pattern}\s+ask",
        # "what did she/ling say about <topic>"
        rf"what\s+did\s+{ling_pattern}\s+say\s+about",
        # "what did she/ling text"
        rf"what\s+did\s+{ling_pattern}\s+text",
        # "did ling/she say/mention/ask/talk about..."
        rf"did\s+{ling_pattern}\s+(?:say|mention|ask|talk|text|bring\s+up)",
        # "what are ling's/her plans..."
        rf"what\s+(?:are|were)\s+{ling_pattern}(?:'s|\s+)?\s*(?:plans|questions|requests|problems|concerns|updates|topics)",
        # "any updates from/on ling/her..."
        rf"(?:any|what)\s+updates?\s+(?:from|on|about)\s+{ling_pattern}",
        # "tell me what ling/she said/talked about..."
        rf"tell\s+me\s+what\s+{ling_pattern}\s+(?:said|talked|texted|asked|mentioned)",
        # "how is/was ling doing/feeling/today"
        rf"how\s+(?:is|was)\s+{ling_pattern}\s+(?:doing|feeling|today)",
        rf"how(?:'s|\s+is)\s+{ling_pattern}",
        # "summarize ling's/her conversation/day/messages"
        rf"summarize\s+{ling_pattern}(?:'s|\s+)?\s*(?:conversation|day|messages|chat|texts)",
        # "what has she been doing/talking about"
        rf"what\s+has\s+{ling_pattern}\s+been\s+(?:doing|talking|saying)",
        # "ling/lingling today/yesterday"
        rf"\b{ling_pattern}\s+(?:today|yesterday|this\s+week)\b",
    ]

    for pat in query_patterns:
        if re.search(pat, msg, re.IGNORECASE):
            return True

    return False


async def answer_yuke_query_about_ling(user_message: str, user_id: int) -> str:
    """
    Answer Yuke's natural language question about Lingling's messages and conversation history.
    Strictly grounded in database records: messages, memories, and summaries.
    ZERO FABRICATION: If information is not in the records, explicitly states it was not found.
    """
    ling_id = GIRLFRIEND_USER_ID
    msg_lower = user_message.lower()

    # Determine date filters if any (Cambodia timezone)
    now_cambodia = datetime.now(ZoneInfo("Asia/Phnom_Penh"))
    target_date = None
    if "today" in msg_lower:
        target_date = now_cambodia.strftime("%Y-%m-%d")
    elif "yesterday" in msg_lower:
        target_date = (now_cambodia - timedelta(days=1)).strftime("%Y-%m-%d")

    # Fetch messages
    if target_date:
        messages = db_search_messages_by_date(ling_id, target_date)
    else:
        messages = db_get_recent_messages_with_dates(ling_id, limit=35)

    # Keyword search if specific topics mentioned
    keywords_to_check = []
    for word in re.findall(r"\b[a-zA-Z]{4,}\b", msg_lower):
        if word not in (
            "what", "that", "this", "about", "today", "yesterday", "ling", "lingling",
            "said", "talk", "talking", "tell", "asked", "mention", "mentioned", "with",
            "from", "have", "been", "were", "does", "doing", "some", "more", "then"
        ):
            keywords_to_check.append(word)

    keyword_messages = []
    for kw in keywords_to_check[:3]:
        matched = db_search_messages_by_keyword(ling_id, kw, limit=10)
        keyword_messages.extend(matched)

    # Semantic search: find relevant messages across time even without exact keywords
    semantic_matches = await semantic_search_history(ling_id, user_message, top_k=8)

    # Deduplicate messages by id or (role, text, created_at)
    seen_ids = set()
    combined_messages = []
    for m in messages + keyword_messages:
        mid = m.get("id") or (m.get("created_at"), m.get("text"))
        if mid not in seen_ids:
            seen_ids.add(mid)
            combined_messages.append(m)

    # Fetch memories, summaries, and profile
    memories = db_get_memories_for_user(ling_id, limit=25)
    summaries = db_get_recent_summaries(ling_id, limit=7)
    profile = db_get_user_profile(ling_id)

    # Check if there is literally no recorded data for Lingling
    if not combined_messages and not memories and not summaries and not semantic_matches:
        return "I checked our conversation history bro, and Lingling hasn't texted me yet or there are no recorded messages from her."

    # Build evidence document
    lines = []
    lines.append("=== RECORDED CONVERSATION MESSAGES FROM LINGLING (Asia/Phnom_Penh) ===")
    for m in combined_messages[-30:]:
        role = "Lingling" if m.get("role") == "user" else "Bot"
        ts = format_cambodia_time(m.get("created_at"))
        d_str = m.get("date_str", "")
        lines.append(f"[{d_str} {ts}] {role}: \"{m.get('text', '')}\"")

    if semantic_matches:
        lines.append("\n=== SEMANTICALLY RELEVANT MESSAGES ACROSS CONVERSATION HISTORY ===")
        for sm in semantic_matches:
            lines.append(f"• (Relevance: {sm['score']:.2f}) \"{sm['text']}\"")

    if memories:
        lines.append("\n=== EXTRACTED IMPORTANT MEMORIES FROM HER MESSAGES ===")
        for mem in memories[:20]:
            lines.append(f"• [{mem.get('memory_type')}] ({mem.get('date_str')}): {mem.get('content')} (Source text: \"{mem.get('original_text')}\")")

    if profile and any(profile.get(k) for k in ("personality_traits", "favorite_things", "ongoing_topics", "recurring_concerns")):
        lines.append("\n=== KNOWN USER PROFILE INSIGHTS ===")
        if profile.get("ongoing_topics"):
            lines.append(f"• Active topics: {', '.join(profile['ongoing_topics'])}")
        if profile.get("recurring_concerns"):
            lines.append(f"• Recurring concerns: {', '.join(profile['recurring_concerns'])}")
        if profile.get("favorite_things"):
            lines.append(f"• Known favorites: {', '.join(profile['favorite_things'])}")

    if summaries:
        lines.append("\n=== RECENT DAILY SUMMARIES ===")
        for s in summaries[:5]:
            lines.append(f"• {s.get('date_str')}: {s.get('summary')} (Topics: {s.get('topics')})")

    evidence_doc = "\n".join(lines)

    query_prompt = f"""You are Yuke's loyal, trustworthy AI companion answering his question about his girlfriend Lingling's recent messages and conversations.
Yuke's question: "{user_message}"

Below is the verified record from the database of Lingling's messages, memories, and summaries:
{evidence_doc}

REASONING INSTRUCTIONS:
1. Break down Yuke's query: identify what specific topic, person, exam, plan, or feeling he is inquiring about.
2. Cross-reference evidence: look at recent messages, semantically relevant matches, memories, and profile insights.
3. Synthesize the answer logically: connect related threads across time to provide clear, helpful context.
4. STRICT ZERO-FABRICATION: Answer based SOLELY on what Lingling actually said in the evidence above. Never invent conversations, assume feelings, or hallucinate events.
5. IF NOT MENTIONED: If Yuke is asking about a topic, question, plan, or date that Lingling did NOT discuss or mention in the records, state directly and clearly that she has not mentioned it in her chats with the bot (e.g., "She hasn't mentioned anything about her business in our chats recently bro.").
6. TONE & IDENTITY: Address Yuke directly as 'bro' or 'Yuke'. Be concise, honest, and helpful. Do NOT confuse Yuke and Lingling.
"""

    try:
        reply = await generate_gemini_response(
            query_prompt,
            system_instruction="Strictly grounded question-answering assistant. Multi-step reasoning with zero hallucinations.",
            max_output_tokens=2048,
            thinking_level="medium",
        )
        reply = validate_and_sanitize_response(reply, "yuke")
        return reply

    except Exception as e:
        logger.error(f"Error answering Yuke query about Ling: {e}")
        # Grounded fallback if Gemini fails:
        if target_date:
            today_ling = [m["text"] for m in combined_messages if m.get("role") == "user"]
            if today_ling:
                joined = "\n".join(f"• \"{t}\"" for t in today_ling[-5:])
                return f"Here is what Ling texted me today bro:\n{joined}"
            return f"Ling hasn't texted me anything today ({target_date}) bro."
        return "I had trouble generating the answer bro, but you can ask me again in a second!"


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
