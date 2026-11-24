"""
Database module for Yuke's Love Bot.
Provides persistent storage across PostgreSQL (cloud/production) and SQLite (local/offline).
Manages users, conversation messages, structured memories, daily summaries,
learned facts, mood logs, and memory clear markers.

Performance notes:
  - PostgreSQL: uses a ThreadedConnectionPool (2–5 connections) to avoid
    a new TCP handshake on every query.
  - SQLite: per-call connect with WAL journal mode for concurrent reads.
  - `_USE_POSTGRES` is computed once at import time (constant for process lifetime).
  - `db_record_user` is throttled to at most once per hour per user to avoid
    a DB round-trip on every incoming message.
"""

import os
import time
import json
import math
import threading
import sqlite3
import logging
import contextlib
from collections import defaultdict
from typing import List, Dict, Optional, Any

import psycopg2
import psycopg2.extras
import psycopg2.pool

from config import DATABASE_URL, DB_SSLMODE, SQLITE_DB_PATH, get_cambodia_date

logger = logging.getLogger(__name__)

# ── Compile-time backend flag (constant for process lifetime) ──────────────
_USE_POSTGRES: bool = bool(DATABASE_URL and DATABASE_URL.strip())

# ── PostgreSQL connection pool (lazy-initialised in init_db) ──────────────
_pg_pool: Optional[psycopg2.pool.ThreadedConnectionPool] = None
_PG_MAX_CONN = 10
# getconn() raises immediately when the pool is exhausted; this makes threads wait instead.
_pg_sema = threading.BoundedSemaphore(_PG_MAX_CONN)

# ── Fast in-memory caches (instant 0ms reads) ─────────────────────────────
_facts_cache: Dict[int, List[str]] = defaultdict(list)
_cleared_at_cache: Dict[int, float] = {}
_in_memory_messages: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
_in_memory_moods: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
_in_memory_memories: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
_in_memory_summaries: Dict[int, Dict[str, Dict[str, Any]]] = defaultdict(dict)
_in_memory_profiles: Dict[int, Dict[str, Any]] = {}
_in_memory_embeddings: Dict[int, List[Dict[str, Any]]] = defaultdict(list)

# ── Per-user record throttle: skip DB upsert if seen within last 3600 s ───
_user_last_seen: Dict[int, float] = {}
_USER_RECORD_INTERVAL: float = 3600.0


# ── Legacy helpers (kept for backward-compat with existing callers) ────────
def is_postgres() -> bool:
    """Return True if PostgreSQL backend is active."""
    return _USE_POSTGRES


def _get_sqlite_conn() -> sqlite3.Connection:
    """Return a WAL-mode SQLite connection (per-call; SQLite handles concurrency via WAL)."""
    os.makedirs(os.path.dirname(SQLITE_DB_PATH), exist_ok=True)
    conn = sqlite3.connect(SQLITE_DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


@contextlib.contextmanager
def _db_connection():
    """
    Context manager that yields a DB connection.
    - PostgreSQL: borrows from the pool, returns after use.
    - SQLite: opens a fresh WAL-mode connection (pool not needed for embedded DB).
    """
    global _pg_pool
    if _USE_POSTGRES:
        if _pg_pool is None:
            # Pool not yet created (rare: init_db() wasn't called yet)
            conn = psycopg2.connect(DATABASE_URL, sslmode=DB_SSLMODE, connect_timeout=5)
            try:
                yield conn
                conn.commit()
            except Exception:
                with contextlib.suppress(Exception):
                    conn.rollback()
                raise
            finally:
                with contextlib.suppress(Exception):
                    conn.close()
        else:
            if not _pg_sema.acquire(timeout=30):
                raise RuntimeError("Timed out waiting for a database connection")
            try:
                conn = _pg_pool.getconn()
                try:
                    yield conn
                    conn.commit()
                except Exception:
                    with contextlib.suppress(Exception):
                        conn.rollback()
                    raise
                finally:
                    _pg_pool.putconn(conn)
            finally:
                _pg_sema.release()
    else:
        conn = _get_sqlite_conn()
        try:
            yield conn
            conn.commit()
        except Exception:
            with contextlib.suppress(Exception):
                conn.rollback()
            raise
        finally:
            with contextlib.suppress(Exception):
                conn.close()


def _run_sql(query: str, params: tuple = (), fetch: str = "none", raise_on_error: bool = False) -> Any:
    """
    Execute SQL query safely across either PostgreSQL or SQLite.
    Automatically converts %s placeholders to ? for SQLite.
    Uses the connection pool (PG) or a WAL SQLite connection.
    Logs a WARNING if query takes longer than 200 ms.
    """
    _t0 = time.monotonic()
    actual_query = query if _USE_POSTGRES else query.replace("%s", "?")
    try:
        with _db_connection() as conn:
            cur = conn.cursor()
            cur.execute(actual_query, params)

            result = None
            if fetch == "all":
                rows = cur.fetchall()
                if _USE_POSTGRES:
                    result = [dict(r) if isinstance(r, dict) else r for r in rows]
                else:
                    result = [dict(r) for r in rows]
            elif fetch == "one":
                row = cur.fetchone()
                if row:
                    result = dict(row) if not _USE_POSTGRES else row
            elif fetch == "rowcount":
                result = cur.rowcount

            cur.close()
            _elapsed = time.monotonic() - _t0
            if _elapsed > 0.2:
                logger.warning(f"⚠️ Slow DB query ({_elapsed:.3f}s): {actual_query[:80].strip()}")
            return result
    except Exception as e:
        logger.error(f"Database error ({time.monotonic() - _t0:.3f}s): {e}")
        if raise_on_error:
            raise
        return None


def init_db() -> None:
    """Initialize persistent database tables, connection pool, and run schema migrations."""
    global _pg_pool
    id_type = "SERIAL PRIMARY KEY" if _USE_POSTGRES else "INTEGER PRIMARY KEY AUTOINCREMENT"
    real_type = "DOUBLE PRECISION" if _USE_POSTGRES else "REAL"

    # ── Create PostgreSQL connection pool ─────────────────────────────────
    if _USE_POSTGRES and _pg_pool is None:
        try:
            _pg_pool = psycopg2.pool.ThreadedConnectionPool(
                minconn=2,
                maxconn=_PG_MAX_CONN,
                dsn=DATABASE_URL,
                sslmode=DB_SSLMODE,
                connect_timeout=5,
            )
            logger.info(f"🔌 PostgreSQL connection pool created (2–{_PG_MAX_CONN} connections)")
        except Exception as pool_err:
            logger.error(f"Failed to create PG connection pool: {pool_err}")
            _pg_pool = None  # Fall through to fallback per-call connect in _db_connection()

    try:
        with _db_connection() as conn:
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

            # 3. Important Memories Table (topics, questions, requests, plans, problems, details)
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

            # 8. User Profiles Table (Synthesized long-term personality, preferences & concerns)
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS user_profiles (
                    user_id BIGINT PRIMARY KEY,
                    profile_json TEXT NOT NULL,
                    updated_at {real_type} NOT NULL
                );
                """
            )

            # 9. Message Embeddings Table (Semantic vector representations for similarity search)
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS message_embeddings (
                    id {id_type},
                    user_id BIGINT NOT NULL,
                    message_id BIGINT DEFAULT NULL,
                    text TEXT NOT NULL,
                    vector TEXT NOT NULL,
                    created_at {real_type} NOT NULL
                );
                """
            )

            # 10. Reminders Table (Yuke-scheduled notifications for Ling)
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS reminders (
                    id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    remind_at {real_type} NOT NULL,
                    sent INTEGER NOT NULL DEFAULT 0
                );
                """
            )

            # ── Performance indexes (safe: CREATE INDEX IF NOT EXISTS) ────
            index_stmts = [
                # messages: most-read queries filter by chat_id + created_at or date_str
                "CREATE INDEX IF NOT EXISTS idx_messages_chat_created ON messages (chat_id, created_at DESC);",
                "CREATE INDEX IF NOT EXISTS idx_messages_chat_date    ON messages (chat_id, date_str);",
                # important_memories: filter by user_id and optionally memory_type
                "CREATE INDEX IF NOT EXISTS idx_memories_user_type    ON important_memories (user_id, memory_type);",
                # mood_logs: filter by chat_id + created_at range
                "CREATE INDEX IF NOT EXISTS idx_mood_chat_created     ON mood_logs (chat_id, created_at DESC);",
                # facts: filter by chat_id
                "CREATE INDEX IF NOT EXISTS idx_facts_chat            ON facts (chat_id);",
                # conversation_summaries: filter by user_id (date_str already in UNIQUE constraint)
                "CREATE INDEX IF NOT EXISTS idx_summaries_user        ON conversation_summaries (user_id);",
                # message_embeddings: filter by user_id
                "CREATE INDEX IF NOT EXISTS idx_embeddings_user       ON message_embeddings (user_id);",
            ]

            for stmt in index_stmts:
                try:
                    cur.execute(stmt)
                except Exception as idx_err:
                    logger.debug(f"Index creation notice: {idx_err}")

            # Backward compatibility schema migration for messages table
            try:
                if _USE_POSTGRES:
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

            cur.close()

        backend_name = "PostgreSQL cloud DB" if _USE_POSTGRES else f"local SQLite DB ({SQLITE_DB_PATH})"
        logger.info(f"Database initialized successfully with {backend_name} ✅")
        db_prune_old_embeddings()
    except Exception as e:
        logger.error(f"Failed to init database: {e}")




# ──────────────────────────────────────────────
# User Tracking
# ──────────────────────────────────────────────
def db_record_user(user_id: int, role: str, display_name: Optional[str] = None) -> None:
    """
    Record or update user activity and role in the database.
    Throttled: at most one DB UPSERT per user per hour to avoid a round-trip
    on every incoming message (identity does not change between messages).
    """
    now = time.time()
    last_seen = _user_last_seen.get(user_id, 0.0)
    if now - last_seen < _USER_RECORD_INTERVAL:
        return  # Skip — already recorded recently

    _user_last_seen[user_id] = now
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
        if _USE_POSTGRES:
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
        if _USE_POSTGRES:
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
        if _USE_POSTGRES:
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
        if _USE_POSTGRES:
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
        if _USE_POSTGRES:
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
        if _USE_POSTGRES:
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
        if _USE_POSTGRES:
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
    try:
        res = _run_sql(query, (chat_id, fact_clean, category, time.time()), fetch="rowcount", raise_on_error=True)
    except Exception as e:
        # DB failure is not the same as "duplicate": the fact stays in the RAM cache only.
        logger.warning(f"Fact kept in memory only (DB write failed): {e}")
        return False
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
        if _USE_POSTGRES:
            return [{"score": r[0], "label": r[1], "at": r[2]} for r in rows]
        return [{"score": r["mood_score"], "label": r["mood_label"], "at": r["created_at"]} for r in rows]

    return [
        {"score": m["score"], "label": m["label"], "at": m["at"]}
        for m in _in_memory_moods[chat_id]
        if m["at"] > since
    ]


# ──────────────────────────────────────────────
# User Profiles (Synthesized Long-Term Personality & Insights)
# ──────────────────────────────────────────────
def db_save_user_profile(user_id: int, profile: Dict[str, Any]) -> None:
    """Save or update synthesized long-term profile data for a user."""
    now = time.time()
    _in_memory_profiles[user_id] = profile

    profile_json = json.dumps(profile, ensure_ascii=False)
    query = """
        INSERT INTO user_profiles (user_id, profile_json, updated_at)
        VALUES (%s, %s, %s)
        ON CONFLICT (user_id) DO UPDATE SET
            profile_json = excluded.profile_json,
            updated_at = excluded.updated_at
    """
    _run_sql(query, (user_id, profile_json, now))


def db_get_user_profile(user_id: int) -> Dict[str, Any]:
    """Retrieve synthesized profile for a user, returning default dict if not found."""
    if user_id in _in_memory_profiles:
        return _in_memory_profiles[user_id]

    query = "SELECT profile_json FROM user_profiles WHERE user_id = %s"
    row = _run_sql(query, (user_id,), fetch="one")
    if row:
        raw_json = row[0] if _USE_POSTGRES else row["profile_json"]
        try:
            parsed = json.loads(raw_json)
            _in_memory_profiles[user_id] = parsed
            return parsed
        except Exception as e:
            logger.warning(f"Failed to parse profile JSON for {user_id}: {e}")

    return {
        "personality_traits": [],
        "favorite_things": [],
        "recurring_concerns": [],
        "ongoing_topics": [],
        "priorities": [],
        "summary": "",
    }


# ──────────────────────────────────────────────
# Vector Embeddings & Semantic Search
# ──────────────────────────────────────────────
def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    """Compute cosine similarity between two float vectors."""
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    norm_a = math.sqrt(sum(a * a for a in v1))
    norm_b = math.sqrt(sum(b * b for b in v2))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def db_save_embedding(
    user_id: int,
    text: str,
    vector: List[float],
    message_id: Optional[int] = None,
) -> None:
    """Save an embedding vector for a message or memory item."""
    now = time.time()
    vec_json = json.dumps(vector)

    _ensure_embeddings_loaded(user_id)
    _in_memory_embeddings[user_id].append({
        "user_id": user_id,
        "message_id": message_id,
        "text": text,
        "vector": vector,
        "created_at": now,
    })
    if len(_in_memory_embeddings[user_id]) > _MAX_CACHED_EMBEDDINGS:
        del _in_memory_embeddings[user_id][:-_MAX_CACHED_EMBEDDINGS]

    query = """
        INSERT INTO message_embeddings (user_id, message_id, text, vector, created_at)
        VALUES (%s, %s, %s, %s, %s)
    """
    _run_sql(query, (user_id, message_id, text, vec_json, now))


_MAX_CACHED_EMBEDDINGS = 300
_embeddings_loaded: set = set()


def _ensure_embeddings_loaded(user_id: int) -> None:
    """Load persisted embeddings into the RAM cache once per user (before any append)."""
    if user_id in _embeddings_loaded:
        return
    _embeddings_loaded.add(user_id)
    query = """
        SELECT id, message_id, text, vector, created_at
        FROM message_embeddings
        WHERE user_id = %s
        ORDER BY id DESC
        LIMIT %s
    """
    rows = _run_sql(query, (user_id, _MAX_CACHED_EMBEDDINGS), fetch="all")
    loaded = []
    for r in rows or []:
        if _USE_POSTGRES:
            mid, text, vec_raw, ts = r[1], r[2], r[3], r[4]
        else:
            mid, text, vec_raw, ts = r["message_id"], r["text"], r["vector"], r["created_at"]
        try:
            vec = json.loads(vec_raw) if isinstance(vec_raw, str) else vec_raw
            loaded.append({"user_id": user_id, "message_id": mid, "text": text, "vector": vec, "created_at": ts})
        except Exception as e:
            logger.debug(f"Failed to parse embedding vector: {e}")
    # DB rows are newest-first; cache is oldest-first. Keep any entries already appended.
    _in_memory_embeddings[user_id] = list(reversed(loaded)) + _in_memory_embeddings.get(user_id, [])


def db_add_reminder(reminder_id: str, text: str, remind_at: float) -> bool:
    """Persist a reminder. Returns False if the DB write failed."""
    try:
        _run_sql(
            "INSERT INTO reminders (id, text, remind_at, sent) VALUES (%s, %s, %s, 0)",
            (reminder_id, text, remind_at),
            raise_on_error=True,
        )
        return True
    except Exception:
        return False


def db_get_pending_reminders() -> List[Dict[str, Any]]:
    """Return reminders that have not been delivered yet."""
    rows = _run_sql("SELECT id, text, remind_at FROM reminders WHERE sent = 0", fetch="all") or []
    return [
        {"id": r[0], "text": r[1], "remind_at": r[2]} if not isinstance(r, dict)
        else {"id": r["id"], "text": r["text"], "remind_at": r["remind_at"]}
        for r in rows
    ]


def db_mark_reminder_sent(reminder_id: str) -> None:
    _run_sql("UPDATE reminders SET sent = 1 WHERE id = %s", (reminder_id,))


def db_prune_old_embeddings(days: int = 90) -> None:
    """Delete embeddings older than `days` to keep the table and scans small."""
    cutoff = time.time() - days * 86400
    _run_sql("DELETE FROM message_embeddings WHERE created_at < %s", (cutoff,))


def db_get_embeddings_for_user(user_id: int, limit: int = 150) -> List[Dict[str, Any]]:
    """Retrieve saved embeddings for a user to perform vector similarity search."""
    _ensure_embeddings_loaded(user_id)
    return _in_memory_embeddings.get(user_id, [])[-limit:]


def db_search_similar_messages(
    user_id: int,
    query_vector: List[float],
    top_k: int = 6,
    threshold: float = 0.45,
) -> List[Dict[str, Any]]:
    """
    Find top-k most semantically similar messages/memories for a user
    using cosine similarity on vector embeddings.
    """
    embeddings = db_get_embeddings_for_user(user_id, limit=200)
    if not embeddings:
        return []

    scored = []
    for item in embeddings:
        vec = item.get("vector")
        if vec:
            score = cosine_similarity(query_vector, vec)
            if score >= threshold:
                scored.append((score, item))

    # Sort descending by similarity score
    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {"score": score, "text": item["text"], "created_at": item["created_at"], "message_id": item.get("message_id")}
        for score, item in scored[:top_k]
    ]

