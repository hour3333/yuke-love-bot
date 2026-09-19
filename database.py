"""
Database module for Yuke's Love Bot.
Manages persistent conversation history, learned facts, mood logs,
and chat clearing markers with automatic in-memory fallback.
"""

import time
import logging
from collections import defaultdict
from typing import List, Dict, Optional

import psycopg2
import psycopg2.extras

from config import DATABASE_URL

logger = logging.getLogger(__name__)

# Fast in-memory caches (instant 0ms reads)
_facts_cache: Dict[int, List[str]] = defaultdict(list)
_cleared_at_cache: Dict[int, float] = {}
_in_memory_messages: Dict[int, List[Dict[str, any]]] = defaultdict(list)
_in_memory_moods: Dict[int, List[Dict[str, any]]] = defaultdict(list)


def get_db_conn():
    """Get a PostgreSQL connection with a short timeout so queries never hang."""
    if not DATABASE_URL:
        return None
    return psycopg2.connect(DATABASE_URL, sslmode="require", connect_timeout=4)


def init_db() -> None:
    """Initialize persistent PostgreSQL database tables."""
    if not DATABASE_URL:
        logger.warning("DATABASE_URL not set — running in purely in-memory mode!")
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
                    );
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
                    );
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
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chat_clear_markers (
                        chat_id BIGINT PRIMARY KEY,
                        cleared_at DOUBLE PRECISION NOT NULL
                    );
                    """
                )
            conn.commit()
        logger.info("PostgreSQL DB initialized successfully ✅")
    except Exception as e:
        logger.error(f"Failed to init PostgreSQL DB: {e}")


def db_get_cleared_at(chat_id: int) -> float:
    """Get timestamp of when user last ran /clear."""
    if chat_id in _cleared_at_cache:
        return _cleared_at_cache[chat_id]

    if not DATABASE_URL:
        return 0.0

    try:
        with get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT cleared_at FROM chat_clear_markers WHERE chat_id = %s",
                    (chat_id,),
                )
                row = cur.fetchone()
                cleared_at = row[0] if row else 0.0
                _cleared_at_cache[chat_id] = cleared_at
                return cleared_at
    except Exception as e:
        logger.error(f"Failed to get clear marker from DB: {e}")
        return 0.0


def db_clear_user_history(chat_id: int) -> None:
    """
    Mark history as cleared from this timestamp onwards.
    Preserves database records for analytics while hiding them from active chat window.
    """
    now = time.time()
    _cleared_at_cache[chat_id] = now
    _in_memory_messages[chat_id] = [
        msg for msg in _in_memory_messages[chat_id] if msg["created_at"] > now
    ]

    if not DATABASE_URL:
        return

    try:
        with get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO chat_clear_markers (chat_id, cleared_at)
                    VALUES (%s, %s)
                    ON CONFLICT (chat_id) DO UPDATE SET cleared_at = EXCLUDED.cleared_at
                    """,
                    (chat_id, now),
                )
            conn.commit()
    except Exception as e:
        logger.error(f"Failed to save clear marker to DB: {e}")


def db_save_message(chat_id: int, role: str, text: str) -> None:
    """Save a conversation message to persistent cloud DB or in-memory backup."""
    now = time.time()
    _in_memory_messages[chat_id].append({
        "role": role,
        "text": text,
        "created_at": now,
    })

    if not DATABASE_URL:
        return

    try:
        with get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO messages (chat_id, role, text, created_at) VALUES (%s, %s, %s, %s)",
                    (chat_id, role, text, now),
                )
            conn.commit()
    except Exception as e:
        logger.error(f"Failed to save message to DB: {e}")


def db_load_recent_history(chat_id: int, limit: int = 16) -> List[Dict[str, str]]:
    """Load the most recent conversation messages from DB, respecting any /clear timestamp."""
    cleared_at = db_get_cleared_at(chat_id)

    if not DATABASE_URL:
        valid_msgs = [
            m for m in _in_memory_messages[chat_id] if m["created_at"] > cleared_at
        ]
        return [{"role": m["role"], "text": m["text"]} for m in valid_msgs[-limit:]]

    try:
        with get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT role, text
                    FROM messages
                    WHERE chat_id = %s AND created_at > %s
                    ORDER BY id DESC
                    LIMIT %s
                    """,
                    (chat_id, cleared_at, limit),
                )
                rows = cur.fetchall()
                return [{"role": r[0], "text": r[1]} for r in reversed(rows)]
    except Exception as e:
        logger.error(f"Failed to load history from DB: {e}")
        valid_msgs = [
            m for m in _in_memory_messages[chat_id] if m["created_at"] > cleared_at
        ]
        return [{"role": m["role"], "text": m["text"]} for m in valid_msgs[-limit:]]


def db_save_fact(chat_id: int, fact: str, category: str = "general") -> bool:
    """Save a learned fact about the user. Returns True if newly added, False if duplicate."""
    fact_clean = fact.strip()
    if not fact_clean:
        return False

    if fact_clean not in _facts_cache[chat_id]:
        _facts_cache[chat_id].insert(0, fact_clean)

    if not DATABASE_URL:
        return True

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


def db_get_facts(chat_id: int, limit: int = 15) -> List[str]:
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
    now = time.time()
    _in_memory_moods[chat_id].append({
        "score": mood_score,
        "label": mood_label,
        "at": now,
    })

    if not DATABASE_URL:
        return

    try:
        with get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO mood_logs (chat_id, mood_score, mood_label, created_at) VALUES (%s, %s, %s, %s)",
                    (chat_id, mood_score, mood_label, now),
                )
            conn.commit()
    except Exception as e:
        logger.error(f"Failed to log mood: {e}")


def db_get_mood_summary(chat_id: int, days: int = 7) -> List[Dict[str, any]]:
    """Get mood logs for a user over the last N days."""
    since = time.time() - (days * 86400)

    if not DATABASE_URL:
        return [
            {"score": m["score"], "label": m["label"], "at": m["at"]}
            for m in _in_memory_moods[chat_id]
            if m["at"] > since
        ]

    try:
        with get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT mood_score, mood_label, created_at
                    FROM mood_logs
                    WHERE chat_id = %s AND created_at > %s
                    ORDER BY created_at ASC
                    """,
                    (chat_id, since),
                )
                rows = cur.fetchall()
                return [{"score": r[0], "label": r[1], "at": r[2]} for r in rows]
    except Exception as e:
        logger.error(f"Failed to get mood summary: {e}")
        return [
            {"score": m["score"], "label": m["label"], "at": m["at"]}
            for m in _in_memory_moods[chat_id]
            if m["at"] > since
        ]
