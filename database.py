"""
Database module for Yuke's Love Bot.
Provides persistent storage across PostgreSQL (cloud/production) and SQLite (local/offline).
Manages users, conversation messages, structured memories, daily summaries,
learned facts, mood logs, and memory clear markers.
"""

import os
import time
import sqlite3
import logging
from collections import defaultdict
from typing import List, Dict, Optional, Any

import psycopg2
import psycopg2.extras

from config import DATABASE_URL, SQLITE_DB_PATH, get_cambodia_date

logger = logging.getLogger(__name__)

# Fast in-memory caches (instant 0ms reads)
_facts_cache: Dict[int, List[str]] = defaultdict(list)
_cleared_at_cache: Dict[int, float] = {}
_in_memory_messages: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
_in_memory_moods: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
_in_memory_memories: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
_in_memory_summaries: Dict[int, Dict[str, Dict[str, Any]]] = defaultdict(dict)


def is_postgres() -> bool:
    """Return True if a valid PostgreSQL DATABASE_URL is configured."""
    return bool(DATABASE_URL and DATABASE_URL.strip())


def get_db_conn():
    """Get a database connection — PostgreSQL if DATABASE_URL is set, otherwise SQLite."""
    if is_postgres():
        return psycopg2.connect(DATABASE_URL, sslmode="require", connect_timeout=5)
    
    # SQLite connection with directory auto-creation
    os.makedirs(os.path.dirname(SQLITE_DB_PATH), exist_ok=True)
    conn = sqlite3.connect(SQLITE_DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def _run_sql(query: str, params: tuple = (), fetch: str = "none") -> Any:
    """
    Execute SQL query safely across either PostgreSQL or SQLite.
    Automatically converts %s to ? for SQLite and handles commits.
    """
    conn = None
    try:
        conn = get_db_conn()
        use_pg = is_postgres()
        actual_query = query if use_pg else query.replace("%s", "?")
        
        cur = conn.cursor()
        cur.execute(actual_query, params)
        
        result = None
        if fetch == "all":
            rows = cur.fetchall()
            if use_pg:
                result = [dict(r) if isinstance(r, dict) else r for r in rows]
            else:
                result = [dict(r) for r in rows]
        elif fetch == "one":
            row = cur.fetchone()
            if row:
                result = dict(row) if not use_pg else row
        elif fetch == "rowcount":
            result = cur.rowcount
            
        conn.commit()
        cur.close()
        return result
    except Exception as e:
        logger.error(f"Database error executing query: {e}")
        if conn:
            try:
                conn.rollback()
            except Exception:
                pass
        return None
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


def init_db() -> None:
    """Initialize persistent database tables and run schema migrations."""
    use_pg = is_postgres()
    id_type = "SERIAL PRIMARY KEY" if use_pg else "INTEGER PRIMARY KEY AUTOINCREMENT"
    real_type = "DOUBLE PRECISION" if use_pg else "REAL"

    try:
        conn = get_db_conn()
        cur = conn.cursor()

        # 1. Users Table
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS users (
                user_id BIGINT PRIMARY KEY,
                role TEXT NOT NULL,
                display_name TEXT,
                first_seen_at {real_type} NOT NULL,
                last_seen_at {real_type} NOT NULL
            );
            """
        )

        # 2. Messages Table
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS messages (
                id {id_type},
                chat_id BIGINT NOT NULL,
                role TEXT NOT NULL,
                text TEXT NOT NULL,
                created_at {real_type} NOT NULL,
                date_str TEXT DEFAULT '',
                message_id BIGINT DEFAULT NULL
            );
            """
        )

        # 3. Important Memories Table (for topics, questions, requests, plans, problems, details)
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS important_memories (
                id {id_type},
                user_id BIGINT NOT NULL,
                date_str TEXT NOT NULL,
                memory_type TEXT NOT NULL,
                content TEXT NOT NULL,
                original_text TEXT NOT NULL,
                created_at {real_type} NOT NULL
            );
            """
        )

        # 4. Conversation Summaries Table (daily compressed context)
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS conversation_summaries (
                id {id_type},
                user_id BIGINT NOT NULL,
                date_str TEXT NOT NULL,
                summary TEXT NOT NULL,
                topics TEXT DEFAULT '',
                created_at {real_type} NOT NULL,
                UNIQUE(user_id, date_str)
            );
            """
        )

        # 5. Learned Facts Table (legacy compatibility)
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS facts (
                id {id_type},
                chat_id BIGINT NOT NULL,
                fact TEXT NOT NULL,
                category TEXT DEFAULT 'general',
                created_at {real_type} NOT NULL,
                UNIQUE(chat_id, fact)
            );
            """
        )

        # 6. Mood Logs Table
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS mood_logs (
                id {id_type},
                chat_id BIGINT NOT NULL,
                mood_score INTEGER NOT NULL,
                mood_label TEXT NOT NULL,
                created_at {real_type} NOT NULL
            );
            """
        )

        # 7. Clear Markers Table
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS chat_clear_markers (
                chat_id BIGINT PRIMARY KEY,
                cleared_at {real_type} NOT NULL
            );
            """
        )

        # Backward compatibility schema migration for messages table
        try:
            if use_pg:
                cur.execute("ALTER TABLE messages ADD COLUMN IF NOT EXISTS date_str TEXT DEFAULT '';")
                cur.execute("ALTER TABLE messages ADD COLUMN IF NOT EXISTS message_id BIGINT DEFAULT NULL;")
            else:
                cur.execute("PRAGMA table_info(messages);")
                columns = [row[1] for row in cur.fetchall()]
                if "date_str" not in columns:
                    cur.execute("ALTER TABLE messages ADD COLUMN date_str TEXT DEFAULT '';")
                if "message_id" not in columns:
                    cur.execute("ALTER TABLE messages ADD COLUMN message_id INTEGER DEFAULT NULL;")
        except Exception as mig_err:
            logger.debug(f"Schema migration notice: {mig_err}")

        conn.commit()
        cur.close()
        conn.close()
        
        backend_name = "PostgreSQL cloud DB" if use_pg else f"local SQLite DB ({SQLITE_DB_PATH})"
        logger.info(f"Database initialized successfully with {backend_name} ✅")
    except Exception as e:
        logger.error(f"Failed to init database: {e}")


# ──────────────────────────────────────────────
# User Tracking
# ──────────────────────────────────────────────
def db_record_user(user_id: int, role: str, display_name: Optional[str] = None) -> None:
    """Record or update user activity and role in the database."""
    now = time.time()
    query = """
        INSERT INTO users (user_id, role, display_name, first_seen_at, last_seen_at)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (user_id) DO UPDATE SET
            role = excluded.role,
            display_name = COALESCE(excluded.display_name, users.display_name),
            last_seen_at = excluded.last_seen_at
    """
    _run_sql(query, (user_id, role, display_name or "", now, now))


def db_get_user(user_id: int) -> Optional[Dict[str, Any]]:
    """Retrieve user record by user_id."""
    query = """
        SELECT user_id, role, display_name, first_seen_at, last_seen_at
        FROM users
        WHERE user_id = %s
    """
    row = _run_sql(query, (user_id,), fetch="one")
    if row:
        if is_postgres():
            return {
                "user_id": row[0],
                "role": row[1],
                "display_name": row[2],
                "first_seen_at": row[3],
                "last_seen_at": row[4],
            }
        return dict(row)
    return None


# ──────────────────────────────────────────────
# Message History & Persistence
# ──────────────────────────────────────────────
def db_save_message(
    chat_id: int,
    role: str,
    text: str,
    message_id: Optional[int] = None,
    date_str: Optional[str] = None,
) -> None:
    """Save a conversation message with exact date partition and message ID."""
    now = time.time()
    d_str = date_str or get_cambodia_date(now)

    # In-memory RAM backup
    _in_memory_messages[chat_id].append({
        "role": role,
        "text": text,
        "created_at": now,
        "date_str": d_str,
        "message_id": message_id,
    })

    query = """
        INSERT INTO messages (chat_id, role, text, created_at, date_str, message_id)
        VALUES (%s, %s, %s, %s, %s, %s)
    """
    _run_sql(query, (chat_id, role, text, now, d_str, message_id))


def db_load_recent_history(chat_id: int, limit: int = 16) -> List[Dict[str, str]]:
    """Load the most recent conversation messages, respecting any /clear timestamp."""
    cleared_at = db_get_cleared_at(chat_id)

    query = """
        SELECT role, text
        FROM messages
        WHERE chat_id = %s AND created_at > %s
        ORDER BY id DESC
        LIMIT %s
    """
    rows = _run_sql(query, (chat_id, cleared_at, limit), fetch="all")
    if rows is not None:
        if is_postgres():
            return [{"role": r[0], "text": r[1]} for r in reversed(rows)]
        return [{"role": r["role"], "text": r["text"]} for r in reversed(rows)]

    # Fallback to RAM cache
    valid_msgs = [m for m in _in_memory_messages[chat_id] if m["created_at"] > cleared_at]
    return [{"role": m["role"], "text": m["text"]} for m in valid_msgs[-limit:]]


def db_get_recent_messages_with_dates(user_id: int, limit: int = 30) -> List[Dict[str, Any]]:
    """Load recent messages including timestamps, dates, and roles for rich memory retrieval."""
    cleared_at = db_get_cleared_at(user_id)
    query = """
        SELECT id, role, text, created_at, date_str
        FROM messages
        WHERE chat_id = %s AND created_at > %s
        ORDER BY id DESC
        LIMIT %s
    """
    rows = _run_sql(query, (user_id, cleared_at, limit), fetch="all")
    if rows is not None:
        if is_postgres():
            return [
                {"id": r[0], "role": r[1], "text": r[2], "created_at": r[3], "date_str": r[4]}
                for r in reversed(rows)
            ]
        return [
            {"id": r["id"], "role": r["role"], "text": r["text"], "created_at": r["created_at"], "date_str": r["date_str"]}
            for r in reversed(rows)
        ]

    valid_msgs = [m for m in _in_memory_messages[user_id] if m["created_at"] > cleared_at]
    return valid_msgs[-limit:]


def db_search_messages_by_date(user_id: int, date_str: str, limit: int = 50) -> List[Dict[str, Any]]:
    """Retrieve all messages sent by or to a user on a specific Cambodia date ('YYYY-MM-DD')."""
    query = """
        SELECT id, role, text, created_at, date_str
        FROM messages
        WHERE chat_id = %s AND date_str = %s
        ORDER BY id ASC
        LIMIT %s
    """
    rows = _run_sql(query, (user_id, date_str, limit), fetch="all")
    if rows is not None:
        if is_postgres():
            return [
                {"id": r[0], "role": r[1], "text": r[2], "created_at": r[3], "date_str": r[4]}
                for r in rows
            ]
        return [
            {"id": r["id"], "role": r["role"], "text": r["text"], "created_at": r["created_at"], "date_str": r["date_str"]}
            for r in rows
        ]
    return [m for m in _in_memory_messages[user_id] if m.get("date_str") == date_str][:limit]


def db_search_messages_by_keyword(user_id: int, keyword: str, limit: int = 30) -> List[Dict[str, Any]]:
    """Search messages containing a specific keyword or phrase for a user."""
    kw_pattern = f"%{keyword.strip()}%"
    query = """
        SELECT id, role, text, created_at, date_str
        FROM messages
        WHERE chat_id = %s AND text ILIKE %s
        ORDER BY id DESC
        LIMIT %s
    """
    if not is_postgres():
        query = query.replace("ILIKE", "LIKE")

    rows = _run_sql(query, (user_id, kw_pattern, limit), fetch="all")
    if rows is not None:
        if is_postgres():
            return [
                {"id": r[0], "role": r[1], "text": r[2], "created_at": r[3], "date_str": r[4]}
                for r in reversed(rows)
            ]
        return [
            {"id": r["id"], "role": r["role"], "text": r["text"], "created_at": r["created_at"], "date_str": r["date_str"]}
            for r in reversed(rows)
        ]

    kw_lower = keyword.lower()
    return [m for m in _in_memory_messages[user_id] if kw_lower in m["text"].lower()][-limit:]


# ──────────────────────────────────────────────
# Structured Important Memories
# (Topics, Questions, Requests, Plans, Problems, Details)
# ──────────────────────────────────────────────
def db_save_memory_item(
    user_id: int,
    memory_type: str,
    content: str,
    original_text: str,
    date_str: Optional[str] = None,
) -> bool:
    """
    Save a structured memory item linking extracted knowledge back to original text and date.
    memory_type: 'topic' | 'detail' | 'question' | 'request' | 'plan' | 'problem'
    """
    clean_content = content.strip()
    if not clean_content or clean_content.upper() == "NONE":
        return False

    now = time.time()
    d_str = date_str or get_cambodia_date(now)

    _in_memory_memories[user_id].append({
        "user_id": user_id,
        "date_str": d_str,
        "memory_type": memory_type,
        "content": clean_content,
        "original_text": original_text,
        "created_at": now,
    })

    query = """
        INSERT INTO important_memories (user_id, date_str, memory_type, content, original_text, created_at)
        VALUES (%s, %s, %s, %s, %s, %s)
    """
    res = _run_sql(query, (user_id, d_str, memory_type, clean_content, original_text, now), fetch="rowcount")
    return bool(res and res > 0)


def db_get_memories_for_user(
    user_id: int,
    memory_type: Optional[str] = None,
    date_str: Optional[str] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """Retrieve structured memories for a user, optionally filtered by type and date."""
    clauses = ["user_id = %s"]
    params = [user_id]

    if memory_type:
        clauses.append("memory_type = %s")
        params.append(memory_type)
    if date_str:
        clauses.append("date_str = %s")
        params.append(date_str)

    params.append(limit)
    where_sql = " AND ".join(clauses)
    query = f"""
        SELECT id, user_id, date_str, memory_type, content, original_text, created_at
        FROM important_memories
        WHERE {where_sql}
        ORDER BY id DESC
        LIMIT %s
    """
    rows = _run_sql(query, tuple(params), fetch="all")
    if rows is not None:
        if is_postgres():
            return [
                {
                    "id": r[0],
                    "user_id": r[1],
                    "date_str": r[2],
                    "memory_type": r[3],
                    "content": r[4],
                    "original_text": r[5],
                    "created_at": r[6],
                }
                for r in rows
            ]
        return [dict(r) for r in rows]

    # Fallback to RAM cache
    cached = _in_memory_memories[user_id]
    if memory_type:
        cached = [m for m in cached if m["memory_type"] == memory_type]
    if date_str:
        cached = [m for m in cached if m["date_str"] == date_str]
    return cached[-limit:]


# ──────────────────────────────────────────────
# Daily Conversation Summaries
# ──────────────────────────────────────────────
def db_save_or_update_summary(
    user_id: int,
    date_str: str,
    summary: str,
    topics: str = "",
) -> None:
    """Save or update a daily compressed summary for long conversation memory."""
    now = time.time()
    _in_memory_summaries[user_id][date_str] = {
        "user_id": user_id,
        "date_str": date_str,
        "summary": summary,
        "topics": topics,
        "created_at": now,
    }

    query = """
        INSERT INTO conversation_summaries (user_id, date_str, summary, topics, created_at)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (user_id, date_str) DO UPDATE SET
            summary = excluded.summary,
            topics = excluded.topics,
            created_at = excluded.created_at
    """
    _run_sql(query, (user_id, date_str, summary, topics, now))


def db_get_recent_summaries(user_id: int, limit: int = 7) -> List[Dict[str, Any]]:
    """Retrieve recent daily summaries for long-term multi-day conversation context."""
    query = """
        SELECT id, user_id, date_str, summary, topics, created_at
        FROM conversation_summaries
        WHERE user_id = %s
        ORDER BY date_str DESC
        LIMIT %s
    """
    rows = _run_sql(query, (user_id, limit), fetch="all")
    if rows is not None:
        if is_postgres():
            return [
                {
                    "id": r[0],
                    "user_id": r[1],
                    "date_str": r[2],
                    "summary": r[3],
                    "topics": r[4],
                    "created_at": r[5],
                }
                for r in reversed(rows)
            ]
        return [dict(r) for r in reversed(rows)]

    cached = list(_in_memory_summaries[user_id].values())
    return sorted(cached, key=lambda x: x["date_str"])[-limit:]


# ──────────────────────────────────────────────
# Clear Marker & Reset Handling
# ──────────────────────────────────────────────
def db_get_cleared_at(chat_id: int) -> float:
    """Get timestamp of when user last cleared chat memory."""
    if chat_id in _cleared_at_cache:
        return _cleared_at_cache[chat_id]

    query = "SELECT cleared_at FROM chat_clear_markers WHERE chat_id = %s"
    row = _run_sql(query, (chat_id,), fetch="one")
    if row:
        val = row[0] if is_postgres() else row["cleared_at"]
        _cleared_at_cache[chat_id] = val
        return val
    return 0.0


def db_clear_user_history(chat_id: int) -> None:
    """Mark history as cleared from this timestamp onwards, preserving records in DB."""
    now = time.time()
    _cleared_at_cache[chat_id] = now
    _in_memory_messages[chat_id] = [
        msg for msg in _in_memory_messages[chat_id] if msg["created_at"] > now
    ]

    query = """
        INSERT INTO chat_clear_markers (chat_id, cleared_at)
        VALUES (%s, %s)
        ON CONFLICT (chat_id) DO UPDATE SET cleared_at = excluded.cleared_at
    """
    _run_sql(query, (chat_id, now))


# ──────────────────────────────────────────────
# Learned Facts (Legacy Compatibility)
# ──────────────────────────────────────────────
def db_save_fact(chat_id: int, fact: str, category: str = "general") -> bool:
    """Save a learned fact about the user. Returns True if newly added, False if duplicate."""
    fact_clean = fact.strip()
    if not fact_clean:
        return False

    if fact_clean not in _facts_cache[chat_id]:
        _facts_cache[chat_id].insert(0, fact_clean)

    query = """
        INSERT INTO facts (chat_id, fact, category, created_at)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (chat_id, fact) DO NOTHING
    """
    res = _run_sql(query, (chat_id, fact_clean, category, time.time()), fetch="rowcount")
    return bool(res and res > 0)


def db_get_facts(chat_id: int, limit: int = 15) -> List[str]:
    """Get saved/learned facts for a user instantly from memory cache or DB."""
    if chat_id in _facts_cache and _facts_cache[chat_id]:
        return _facts_cache[chat_id][:limit]

    query = "SELECT fact FROM facts WHERE chat_id = %s ORDER BY id DESC LIMIT %s"
    rows = _run_sql(query, (chat_id, limit), fetch="all")
    if rows is not None:
        facts = [r[0] if is_postgres() else r["fact"] for r in rows]
        _facts_cache[chat_id] = facts
        return facts
    return []


def db_clear_facts(chat_id: int) -> None:
    """Clear learned facts for a user."""
    _facts_cache[chat_id].clear()
    query = "DELETE FROM facts WHERE chat_id = %s"
    _run_sql(query, (chat_id,))


# ──────────────────────────────────────────────
# Mood Logging
# ──────────────────────────────────────────────
def db_log_mood(chat_id: int, mood_score: int, mood_label: str) -> None:
    """Log a mood snapshot for a user (score 1-5, label e.g. 'happy', 'stressed')."""
    now = time.time()
    _in_memory_moods[chat_id].append({
        "score": mood_score,
        "label": mood_label,
        "at": now,
    })

    query = """
        INSERT INTO mood_logs (chat_id, mood_score, mood_label, created_at)
        VALUES (%s, %s, %s, %s)
    """
    _run_sql(query, (chat_id, mood_score, mood_label, now))


def db_get_mood_summary(chat_id: int, days: int = 7) -> List[Dict[str, Any]]:
    """Get mood logs for a user over the last N days."""
    since = time.time() - (days * 86400)
    query = """
        SELECT mood_score, mood_label, created_at
        FROM mood_logs
        WHERE chat_id = %s AND created_at > %s
        ORDER BY created_at ASC
    """
    rows = _run_sql(query, (chat_id, since), fetch="all")
    if rows is not None:
        if is_postgres():
            return [{"score": r[0], "label": r[1], "at": r[2]} for r in rows]
        return [{"score": r["mood_score"], "label": r["mood_label"], "at": r["created_at"]} for r in rows]

    return [
        {"score": m["score"], "label": m["label"], "at": m["at"]}
        for m in _in_memory_moods[chat_id]
        if m["at"] > since
    ]
