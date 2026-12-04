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
import threading
import math
import re
import sqlite3
import logging
import contextlib
from collections import defaultdict
from difflib import SequenceMatcher
from typing import List, Dict, Optional, Any

import psycopg2
import psycopg2.extras
import psycopg2.pool

from config import DATABASE_URL, DB_SSLMODE, SQLITE_DB_PATH, SEMANTIC_SEARCH_CANDIDATE_LIMIT, get_cambodia_date

logger = logging.getLogger(__name__)


class DatabaseOperationError(RuntimeError):
    """Raised when a database read or write cannot be completed."""


class DatabaseInitializationError(RuntimeError):
    """Raised when the configured persistent database cannot be initialized."""

# ── Compile-time backend flag (constant for process lifetime) ──────────────
_USE_POSTGRES: bool = bool(DATABASE_URL and DATABASE_URL.strip())

# ── PostgreSQL connection pool (lazy-initialised in init_db) ──────────────
_pg_pool: Optional[psycopg2.pool.ThreadedConnectionPool] = None
_PG_MAX_CONN = 10
# getconn() raises immediately when the pool is exhausted; this makes threads wait instead.
_pg_sema = threading.BoundedSemaphore(_PG_MAX_CONN)

# ── Fast in-memory caches (instant 0ms reads) ─────────────────────────────
_facts_cache: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
_in_memory_messages: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
_in_memory_moods: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
_in_memory_memories: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
_in_memory_summaries: Dict[int, Dict[str, Dict[str, Any]]] = defaultdict(dict)
_in_memory_profiles: Dict[int, Dict[str, Any]] = {}
_in_memory_profile_updated_at: Dict[int, float] = {}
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
    db_dir = os.path.dirname(SQLITE_DB_PATH) or "."
    os.makedirs(db_dir, mode=0o700, exist_ok=True)
    if os.name == "posix":
        # Keep private messages and memories inaccessible to other local users.
        os.chmod(db_dir, 0o700)
        fd = os.open(SQLITE_DB_PATH, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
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


def _run_sql(query: str, params: tuple = (), fetch: str = "none") -> Any:
    """
    Execute SQL query safely across either PostgreSQL or SQLite.
    Automatically converts %s placeholders to ? for SQLite.
    Uses the connection pool (PG) or a WAL SQLite connection.
    Logs safe operation metadata if a query fails or takes longer than 200 ms.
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
                operation = actual_query.lstrip().split(maxsplit=1)[0].upper()
                logger.warning("slow_database_operation operation=%s elapsed_seconds=%.3f", operation, _elapsed)
            return result
    except Exception as e:
        operation = query.lstrip().split(maxsplit=1)[0].upper() if query.strip() else "UNKNOWN"
        logger.error(
            "database_operation_failed operation=%s exception_type=%s elapsed_seconds=%.3f",
            operation,
            type(e).__name__,
            time.monotonic() - _t0,
        )
        raise DatabaseOperationError("Database operation failed") from None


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
            logger.info("🔌 PostgreSQL connection pool created (2–5 connections)")
        except Exception as pool_err:
            logger.warning("postgres_pool_unavailable exception_type=%s", type(pool_err).__name__)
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

            # 9b. Reminders (Yuke-scheduled notifications for Ling)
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

            # Keep one semantic vector per Telegram message. Older versions
            # scheduled the same embedding from multiple paths, so compact only
            # duplicate derived vectors; original conversation rows are untouched.
            cur.execute(
                """
                DELETE FROM message_embeddings
                WHERE message_id IS NOT NULL
                  AND id NOT IN (
                      SELECT MAX(id)
                      FROM message_embeddings
                      WHERE message_id IS NOT NULL
                      GROUP BY user_id, message_id
                  );
                """
            )
            cur.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS uq_message_embeddings_user_message
                ON message_embeddings (user_id, message_id)
                WHERE message_id IS NOT NULL;
                """
            )

            # 10. Canonical long-term facts. This is additive so existing history
            # and legacy memory tables remain available during rollout.
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS long_term_memories (
                    id {id_type},
                    user_id BIGINT NOT NULL,
                    entity_key TEXT NOT NULL,
                    category TEXT NOT NULL,
                    fact_key TEXT NOT NULL,
                    related_entities TEXT NOT NULL DEFAULT '[]',
                    content TEXT NOT NULL,
                    importance {real_type} NOT NULL DEFAULT 0.5,
                    confidence {real_type} NOT NULL DEFAULT 0.5,
                    mention_count INTEGER NOT NULL DEFAULT 1,
                    first_seen {real_type} NOT NULL,
                    last_seen {real_type} NOT NULL,
                    updated_at {real_type} NOT NULL,
                    source_message_id BIGINT DEFAULT NULL,
                    previous_content TEXT NOT NULL DEFAULT '',
                    is_correction INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(user_id, entity_key, fact_key)
                );
                """
            )

            # 11. Progressive summaries of older, bounded message chunks.
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS progressive_memory_summaries (
                    id {id_type},
                    user_id BIGINT NOT NULL,
                    start_message_id BIGINT NOT NULL,
                    end_message_id BIGINT NOT NULL,
                    start_date TEXT NOT NULL DEFAULT '',
                    end_date TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL,
                    topics TEXT NOT NULL DEFAULT '',
                    created_at {real_type} NOT NULL,
                    UNIQUE(user_id, start_message_id, end_message_id)
                );
                """
            )

            # 12. Small key/value store for bot state that must survive restarts.
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS bot_state (
                    state_key TEXT PRIMARY KEY,
                    state_value TEXT NOT NULL,
                    updated_at {real_type} NOT NULL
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
                "CREATE INDEX IF NOT EXISTS idx_long_memories_user_updated ON long_term_memories (user_id, updated_at DESC);",
                "CREATE INDEX IF NOT EXISTS idx_long_memories_entity ON long_term_memories (user_id, entity_key, category);",
                "CREATE INDEX IF NOT EXISTS idx_progressive_summaries_user ON progressive_memory_summaries (user_id, created_at DESC);",
            ]

            for stmt in index_stmts:
                try:
                    cur.execute(stmt)
                except Exception as idx_err:
                    logger.warning("database_index_creation_skipped exception_type=%s", type(idx_err).__name__)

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
                logger.error("database_schema_migration_failed exception_type=%s", type(mig_err).__name__)
                raise

            cur.close()

        backend_name = "PostgreSQL" if _USE_POSTGRES else "SQLite"
        logger.info(f"Database initialized successfully with {backend_name} ✅")
        db_prune_old_embeddings()
    except Exception as e:
        logger.error("database_initialization_failed exception_type=%s", type(e).__name__)
        raise DatabaseInitializationError("Configured database initialization failed") from None




# ──────────────────────────────────────────────
# Bot State (small values that must survive restarts)
# ──────────────────────────────────────────────
def db_get_state(key: str) -> Optional[str]:
    """Return a stored bot-state value, or None when it was never set."""
    row = _run_sql("SELECT state_value FROM bot_state WHERE state_key = %s", (key,), fetch="one")
    if not row:
        return None
    return row[0] if is_postgres() else row["state_value"]


def db_set_state(key: str, value: str) -> None:
    """Insert or replace a bot-state value."""
    _run_sql(
        """
        INSERT INTO bot_state (state_key, state_value, updated_at)
        VALUES (%s, %s, %s)
        ON CONFLICT (state_key) DO UPDATE SET
            state_value = excluded.state_value,
            updated_at = excluded.updated_at
        """,
        (key, value, time.time()),
    )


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

    query = """
        INSERT INTO users (user_id, role, display_name, first_seen_at, last_seen_at)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (user_id) DO UPDATE SET
            role = excluded.role,
            display_name = COALESCE(excluded.display_name, users.display_name),
            last_seen_at = excluded.last_seen_at
    """
    _run_sql(query, (user_id, role, display_name or "", now, now))
    _user_last_seen[user_id] = now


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
    created_at: Optional[float] = None,
) -> None:
    """Save a conversation message with exact date partition and message ID."""
    now = created_at if created_at is not None else time.time()
    d_str = date_str or get_cambodia_date(now)

    query = """
        INSERT INTO messages (chat_id, role, text, created_at, date_str, message_id)
        VALUES (%s, %s, %s, %s, %s, %s)
    """
    _run_sql(query, (chat_id, role, text, now, d_str, message_id))
    _in_memory_messages[chat_id].append({
        "role": role,
        "text": text,
        "created_at": now,
        "date_str": d_str,
        "message_id": message_id,
    })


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
    cleared_at = db_get_cleared_at(user_id)
    query = """
        SELECT id, role, text, created_at, date_str
        FROM messages
        WHERE chat_id = %s AND date_str = %s AND created_at > %s
        ORDER BY id ASC
        LIMIT %s
    """
    rows = _run_sql(query, (user_id, date_str, cleared_at, limit), fetch="all")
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
    return [
        m for m in _in_memory_messages[user_id]
        if m.get("date_str") == date_str and m["created_at"] > cleared_at
    ][:limit]


def db_search_messages_by_keyword(user_id: int, keyword: str, limit: int = 30) -> List[Dict[str, Any]]:
    """Search messages containing a specific keyword or phrase for a user."""
    cleared_at = db_get_cleared_at(user_id)
    kw_pattern = f"%{keyword.strip()}%"
    query = """
        SELECT id, role, text, created_at, date_str
        FROM messages
        WHERE chat_id = %s AND created_at > %s AND text ILIKE %s
        ORDER BY id DESC
        LIMIT %s
    """
    if not is_postgres():
        query = query.replace("ILIKE", "LIKE")

    rows = _run_sql(query, (user_id, cleared_at, kw_pattern, limit), fetch="all")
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
    return [
        m for m in _in_memory_messages[user_id]
        if m["created_at"] > cleared_at and kw_lower in m["text"].lower()
    ][-limit:]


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
    created_at: Optional[float] = None,
) -> bool:
    """
    Save a structured memory item linking extracted knowledge back to original text and date.
    memory_type: 'topic' | 'detail' | 'question' | 'request' | 'plan' | 'problem'
    """
    clean_content = content.strip()
    if not clean_content or clean_content.upper() == "NONE":
        return False

    now = created_at if created_at is not None else time.time()
    d_str = date_str or get_cambodia_date(now)

    # Gemini can phrase the same extracted item slightly differently on
    # repeated messages. Avoid growing the legacy activity log with near copies.
    cleared_at = db_get_cleared_at(user_id)
    duplicate_rows = _run_sql(
        """SELECT content FROM important_memories
           WHERE user_id = %s AND memory_type = %s AND created_at > %s
           ORDER BY created_at DESC LIMIT 200""",
        (user_id, memory_type, cleared_at),
        fetch="all",
    ) or []
    clean_norm = " ".join(re.findall(r"[a-z0-9]+", clean_content.lower()))
    for row in duplicate_rows:
        existing_content = row[0] if _USE_POSTGRES else row["content"]
        existing_norm = " ".join(re.findall(r"[a-z0-9]+", str(existing_content).lower()))
        if clean_norm == existing_norm or SequenceMatcher(None, clean_norm, existing_norm).ratio() >= 0.94:
            return False

    query = """
        INSERT INTO important_memories (user_id, date_str, memory_type, content, original_text, created_at)
        VALUES (%s, %s, %s, %s, %s, %s)
    """
    res = _run_sql(query, (user_id, d_str, memory_type, clean_content, original_text, now), fetch="rowcount")
    _in_memory_memories[user_id].append({
        "user_id": user_id,
        "date_str": d_str,
        "memory_type": memory_type,
        "content": clean_content,
        "original_text": original_text,
        "created_at": now,
    })
    return bool(res and res > 0)


def db_get_memories_for_user(
    user_id: int,
    memory_type: Optional[str] = None,
    date_str: Optional[str] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """Retrieve structured memories for a user, optionally filtered by type and date."""
    cleared_at = db_get_cleared_at(user_id)
    clauses = ["user_id = %s", "created_at > %s"]
    params = [user_id, cleared_at]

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
    cached = [m for m in _in_memory_memories[user_id] if m["created_at"] > cleared_at]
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
    created_at: Optional[float] = None,
) -> None:
    """Save or update a daily compressed summary for long conversation memory."""
    now = created_at if created_at is not None else time.time()

    query = """
        INSERT INTO conversation_summaries (user_id, date_str, summary, topics, created_at)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (user_id, date_str) DO UPDATE SET
            summary = excluded.summary,
            topics = excluded.topics,
            created_at = excluded.created_at
        WHERE conversation_summaries.created_at <= excluded.created_at
    """
    changed = _run_sql(query, (user_id, date_str, summary, topics, now), fetch="rowcount")
    existing = _in_memory_summaries[user_id].get(date_str)
    if changed and (existing is None or existing["created_at"] <= now):
        _in_memory_summaries[user_id][date_str] = {
            "user_id": user_id,
            "date_str": date_str,
            "summary": summary,
            "topics": topics,
            "created_at": now,
        }


def db_get_recent_summaries(user_id: int, limit: int = 7) -> List[Dict[str, Any]]:
    """Retrieve recent daily summaries for long-term multi-day conversation context."""
    cleared_at = db_get_cleared_at(user_id)
    query = """
        SELECT id, user_id, date_str, summary, topics, created_at
        FROM conversation_summaries
        WHERE user_id = %s AND created_at > %s
        ORDER BY date_str DESC
        LIMIT %s
    """
    rows = _run_sql(query, (user_id, cleared_at, limit), fetch="all")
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

    cached = [
        item for item in _in_memory_summaries[user_id].values()
        if item["created_at"] > cleared_at
    ]
    return sorted(cached, key=lambda x: x["date_str"])[-limit:]


# ──────────────────────────────────────────────
# Canonical Long-Term Memory & Progressive Summaries
# ──────────────────────────────────────────────
def db_save_long_term_memory(
    user_id: int,
    entity_key: str,
    category: str,
    fact_key: str,
    content: str,
    related_entities: Optional[List[str]] = None,
    importance: float = 0.6,
    confidence: float = 0.7,
    explicit_correction: bool = False,
    source_message_id: Optional[int] = None,
    created_at: Optional[float] = None,
    if_absent: bool = False,
) -> bool:
    """Upsert a canonical fact, merging repeats and retaining explicit corrections.

    With if_absent=True an existing (user, entity, key) row is left untouched,
    which makes one-time copies from the legacy tables safe to re-run.
    """
    clean_content = " ".join((content or "").split())[:1000]
    clean_entity = (entity_key or f"user:{user_id}").strip().lower()[:100]
    clean_category = re.sub(r"[^a-z0-9_-]+", "_", (category or "general").strip().lower())[:60]
    clean_key = re.sub(r"[^a-z0-9_-]+", "_", (fact_key or "").strip().lower()).strip("_")[:120]
    entity_json = json.dumps(sorted({str(entity).strip().lower()[:100] for entity in (related_entities or []) if str(entity).strip()}))
    if not clean_content:
        return False
    if not clean_key:
        clean_key = re.sub(r"[^a-z0-9]+", "_", clean_content.lower()).strip("_")[:120] or "general_fact"

    importance = max(0.0, min(1.0, float(importance)))
    confidence = max(0.0, min(1.0, float(confidence)))
    now = created_at if created_at is not None else time.time()
    correction = 1 if explicit_correction else 0
    query = """
        INSERT INTO long_term_memories (
            user_id, entity_key, category, fact_key, related_entities, content, importance,
            confidence, mention_count, first_seen, last_seen, updated_at, source_message_id,
            previous_content, is_correction
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 1, %s, %s, %s, %s, '', %s)
        ON CONFLICT (user_id, entity_key, fact_key) DO UPDATE SET
            category = excluded.category,
            content = CASE
                WHEN excluded.is_correction = 1 AND long_term_memories.updated_at <= excluded.updated_at
                THEN excluded.content ELSE long_term_memories.content END,
            previous_content = CASE
                WHEN excluded.is_correction = 1 AND long_term_memories.updated_at <= excluded.updated_at
                THEN long_term_memories.content ELSE long_term_memories.previous_content END,
            importance = CASE
                WHEN long_term_memories.importance > excluded.importance
                THEN long_term_memories.importance ELSE excluded.importance END,
            confidence = 1.0 - ((1.0 - long_term_memories.confidence) * (1.0 - excluded.confidence)),
            related_entities = CASE
                WHEN excluded.related_entities = '[]' THEN long_term_memories.related_entities
                ELSE excluded.related_entities END,
            mention_count = long_term_memories.mention_count + 1,
            first_seen = CASE
                WHEN long_term_memories.first_seen < excluded.first_seen
                THEN long_term_memories.first_seen ELSE excluded.first_seen END,
            last_seen = CASE
                WHEN long_term_memories.last_seen > excluded.last_seen
                THEN long_term_memories.last_seen ELSE excluded.last_seen END,
            updated_at = excluded.updated_at,
            source_message_id = COALESCE(excluded.source_message_id, long_term_memories.source_message_id)
        WHERE long_term_memories.updated_at <= excluded.updated_at
    """
    if if_absent:
        query = query.split("ON CONFLICT", 1)[0] + "ON CONFLICT (user_id, entity_key, fact_key) DO NOTHING"
    result = _run_sql(
        query,
        (
            user_id, clean_entity, clean_category, clean_key, entity_json, clean_content,
            importance, confidence, now, now, now, source_message_id, correction,
        ),
        fetch="rowcount",
    )
    return bool(result and result > 0)


def db_get_long_term_memories(
    user_id: int,
    entity_keys: Optional[List[str]] = None,
    limit: int = 300,
) -> List[Dict[str, Any]]:
    """Load durable fact candidates after the user's latest /clear cutoff."""
    cleared_at = db_get_cleared_at(user_id)
    clauses = ["user_id = %s", "updated_at > %s"]
    params: List[Any] = [user_id, cleared_at]
    if entity_keys:
        placeholders = ", ".join(["%s"] * len(entity_keys))
        clauses.append(f"entity_key IN ({placeholders})")
        params.extend(entity_keys)
    params.append(max(1, min(int(limit), 1000)))
    query = f"""
        SELECT id, user_id, entity_key, category, fact_key, related_entities, content, importance,
               confidence, mention_count, first_seen, last_seen, updated_at,
               source_message_id, previous_content
        FROM long_term_memories
        WHERE {' AND '.join(clauses)}
        ORDER BY importance DESC, last_seen DESC
        LIMIT %s
    """
    rows = _run_sql(query, tuple(params), fetch="all") or []
    columns = (
        "id", "user_id", "entity_key", "category", "fact_key", "related_entities", "content",
        "importance", "confidence", "mention_count", "first_seen", "last_seen",
        "updated_at", "source_message_id", "previous_content",
    )
    if _USE_POSTGRES:
        return [dict(zip(columns, row)) for row in rows]
    return [dict(row) for row in rows]


def db_get_messages_for_consolidation(
    user_id: int,
    keep_recent: int = 30,
    batch_size: int = 50,
    threshold: int = 25,
) -> List[Dict[str, Any]]:
    """Return one not-yet-summarized old message chunk, leaving recent turns untouched."""
    cleared_at = db_get_cleared_at(user_id)
    old_boundary = _run_sql(
        """SELECT id FROM messages WHERE chat_id = %s AND created_at > %s
           ORDER BY id DESC LIMIT 1 OFFSET %s""",
        (user_id, cleared_at, max(1, keep_recent)),
        fetch="one",
    )
    if not old_boundary:
        return []
    safe_upper_id = old_boundary[0] if _USE_POSTGRES else old_boundary["id"]

    last_summary = _run_sql(
        """SELECT MAX(end_message_id) AS end_id FROM progressive_memory_summaries
           WHERE user_id = %s AND created_at > %s""",
        (user_id, cleared_at),
        fetch="one",
    )
    last_end_id = (last_summary[0] if _USE_POSTGRES else last_summary["end_id"]) if last_summary else None
    last_end_id = int(last_end_id or 0)
    rows = _run_sql(
        """SELECT id, role, text, created_at, date_str FROM messages
           WHERE chat_id = %s AND created_at > %s AND id > %s AND id <= %s
           ORDER BY id ASC LIMIT %s""",
        (user_id, cleared_at, last_end_id, safe_upper_id, max(1, min(batch_size, 100))),
        fetch="all",
    ) or []
    if len(rows) < max(1, threshold):
        return []
    if _USE_POSTGRES:
        return [
            {"id": r[0], "role": r[1], "text": r[2], "created_at": r[3], "date_str": r[4]}
            for r in rows
        ]
    return [dict(r) for r in rows]


def db_save_progressive_summary(
    user_id: int,
    messages: List[Dict[str, Any]],
    summary: str,
    topics: str = "",
    created_at: Optional[float] = None,
) -> bool:
    """Persist a bounded summary chunk with its message-ID range for incremental work."""
    if not messages or not summary.strip():
        return False
    ordered = sorted(messages, key=lambda message: int(message["id"]))
    start_id = int(ordered[0]["id"])
    end_id = int(ordered[-1]["id"])
    now = created_at if created_at is not None else time.time()
    query = """
        INSERT INTO progressive_memory_summaries (
            user_id, start_message_id, end_message_id, start_date, end_date,
            summary, topics, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (user_id, start_message_id, end_message_id) DO NOTHING
    """
    result = _run_sql(
        query,
        (
            user_id, start_id, end_id,
            str(ordered[0].get("date_str") or ""),
            str(ordered[-1].get("date_str") or ""),
            summary.strip()[:4000], topics.strip()[:1000], now,
        ),
        fetch="rowcount",
    )
    return bool(result and result > 0)


def db_get_progressive_summaries(user_id: int, limit: int = 100) -> List[Dict[str, Any]]:
    """Return stored older conversation chunks while honoring /clear."""
    cleared_at = db_get_cleared_at(user_id)
    rows = _run_sql(
        """SELECT id, user_id, start_message_id, end_message_id, start_date,
                  end_date, summary, topics, created_at
           FROM progressive_memory_summaries
           WHERE user_id = %s AND created_at > %s
           ORDER BY end_message_id DESC LIMIT %s""",
        (user_id, cleared_at, max(1, min(limit, 500))),
        fetch="all",
    ) or []
    columns = (
        "id", "user_id", "start_message_id", "end_message_id", "start_date",
        "end_date", "summary", "topics", "created_at",
    )
    if _USE_POSTGRES:
        return [dict(zip(columns, row)) for row in reversed(rows)]
    return [dict(row) for row in reversed(rows)]


# ──────────────────────────────────────────────
# Clear Marker & Reset Handling
# ──────────────────────────────────────────────
def db_get_cleared_at(chat_id: int) -> float:
    """Get timestamp of when user last cleared chat memory."""
    # Read the durable marker each time so another worker/process cannot leave
    # this process using a stale cutoff and exposing pre-clear data.
    query = "SELECT cleared_at FROM chat_clear_markers WHERE chat_id = %s"
    row = _run_sql(query, (chat_id,), fetch="one")
    if row:
        val = row[0] if is_postgres() else row["cleared_at"]
        return val
    return 0.0


def db_clear_user_history(chat_id: int) -> None:
    """Mark history as cleared from this timestamp onwards, preserving records in DB."""
    now = time.time()
    query = """
        INSERT INTO chat_clear_markers (chat_id, cleared_at)
        VALUES (%s, %s)
        ON CONFLICT (chat_id) DO UPDATE SET cleared_at =
            CASE
                WHEN chat_clear_markers.cleared_at < excluded.cleared_at
                THEN excluded.cleared_at
                ELSE chat_clear_markers.cleared_at
            END
    """
    _run_sql(query, (chat_id, now))
    durable_cutoff = db_get_cleared_at(chat_id)

    _in_memory_messages[chat_id] = [
        msg for msg in _in_memory_messages[chat_id] if msg["created_at"] > durable_cutoff
    ]
    _facts_cache[chat_id] = [item for item in _facts_cache[chat_id] if item["created_at"] > durable_cutoff]
    _in_memory_moods[chat_id] = [item for item in _in_memory_moods[chat_id] if item["at"] > durable_cutoff]
    _in_memory_memories[chat_id] = [
        item for item in _in_memory_memories[chat_id] if item["created_at"] > durable_cutoff
    ]
    _in_memory_summaries[chat_id] = {
        key: item for key, item in _in_memory_summaries[chat_id].items()
        if item["created_at"] > durable_cutoff
    }
    if _in_memory_profile_updated_at.get(chat_id, 0.0) <= durable_cutoff:
        _in_memory_profiles.pop(chat_id, None)
        _in_memory_profile_updated_at.pop(chat_id, None)
    _in_memory_embeddings[chat_id] = [
        item for item in _in_memory_embeddings[chat_id] if item["created_at"] > durable_cutoff
    ]


# ──────────────────────────────────────────────
# Learned Facts (Legacy Compatibility)
# ──────────────────────────────────────────────
def db_save_fact(
    chat_id: int,
    fact: str,
    category: str = "general",
    created_at: Optional[float] = None,
) -> bool:
    """Save a learned fact about the user. Returns True if newly added, False if duplicate."""
    fact_clean = fact.strip()
    if not fact_clean:
        return False

    now = created_at if created_at is not None else time.time()
    query = """
        INSERT INTO facts (chat_id, fact, category, created_at)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (chat_id, fact) DO UPDATE SET
            category = excluded.category,
            created_at = excluded.created_at
        WHERE facts.created_at <= excluded.created_at
    """
    res = _run_sql(query, (chat_id, fact_clean, category, now), fetch="rowcount")
    if res and res > 0:
        existing = next((item for item in _facts_cache[chat_id] if item["fact"] == fact_clean), None)
        if existing is None:
            _facts_cache[chat_id].append({"fact": fact_clean, "created_at": now})
        elif existing["created_at"] <= now:
            existing["created_at"] = now
        _facts_cache[chat_id].sort(key=lambda item: item["created_at"], reverse=True)
    return bool(res and res > 0)


def db_get_facts(chat_id: int, limit: int = 15) -> List[str]:
    """Get saved/learned facts for a user instantly from memory cache or DB."""
    cleared_at = db_get_cleared_at(chat_id)
    cached = [item for item in _facts_cache[chat_id] if item["created_at"] > cleared_at]
    if cached:
        return [item["fact"] for item in cached[:limit]]

    query = "SELECT fact, created_at FROM facts WHERE chat_id = %s AND created_at > %s ORDER BY id DESC LIMIT %s"
    rows = _run_sql(query, (chat_id, cleared_at, limit), fetch="all")
    if rows is not None:
        cached_facts = [
            {"fact": r[0], "created_at": r[1]} if _USE_POSTGRES
            else {"fact": r["fact"], "created_at": r["created_at"]}
            for r in rows
        ]
        _facts_cache[chat_id] = cached_facts
        return [item["fact"] for item in cached_facts]
    return []


def db_clear_facts(chat_id: int) -> None:
    """Clear learned facts for a user."""
    query = "DELETE FROM facts WHERE chat_id = %s"
    _run_sql(query, (chat_id,))
    _facts_cache[chat_id].clear()


# ──────────────────────────────────────────────
# Mood Logging
# ──────────────────────────────────────────────
def db_log_mood(
    chat_id: int,
    mood_score: int,
    mood_label: str,
    created_at: Optional[float] = None,
) -> None:
    """Log a mood snapshot for a user (score 1-5, label e.g. 'happy', 'stressed')."""
    now = created_at if created_at is not None else time.time()

    query = """
        INSERT INTO mood_logs (chat_id, mood_score, mood_label, created_at)
        VALUES (%s, %s, %s, %s)
    """
    _run_sql(query, (chat_id, mood_score, mood_label, now))
    _in_memory_moods[chat_id].append({
        "score": mood_score,
        "label": mood_label,
        "at": now,
    })


def db_get_mood_summary(chat_id: int, days: int = 7) -> List[Dict[str, Any]]:
    """Get mood logs for a user over the last N days."""
    since = time.time() - (days * 86400)
    cleared_at = db_get_cleared_at(chat_id)
    since = max(since, cleared_at)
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
def db_save_user_profile(
    user_id: int,
    profile: Dict[str, Any],
    updated_at: Optional[float] = None,
) -> None:
    """Save or update synthesized long-term profile data for a user."""
    now = updated_at if updated_at is not None else time.time()

    profile_json = json.dumps(profile, ensure_ascii=False)
    query = """
        INSERT INTO user_profiles (user_id, profile_json, updated_at)
        VALUES (%s, %s, %s)
        ON CONFLICT (user_id) DO UPDATE SET
            profile_json = excluded.profile_json,
            updated_at = excluded.updated_at
        WHERE user_profiles.updated_at <= excluded.updated_at
    """
    changed = _run_sql(query, (user_id, profile_json, now), fetch="rowcount")
    if changed and now >= _in_memory_profile_updated_at.get(user_id, 0.0):
        _in_memory_profiles[user_id] = profile
        _in_memory_profile_updated_at[user_id] = now


def db_get_user_profile(user_id: int) -> Dict[str, Any]:
    """Retrieve synthesized profile for a user, returning default dict if not found."""
    cleared_at = db_get_cleared_at(user_id)
    if (
        user_id in _in_memory_profiles
        and _in_memory_profile_updated_at.get(user_id, 0.0) > cleared_at
    ):
        return _in_memory_profiles[user_id]

    query = "SELECT profile_json, updated_at FROM user_profiles WHERE user_id = %s AND updated_at > %s"
    row = _run_sql(query, (user_id, cleared_at), fetch="one")
    if row:
        raw_json = row[0] if _USE_POSTGRES else row["profile_json"]
        updated_at = row[1] if _USE_POSTGRES else row["updated_at"]
        try:
            parsed = json.loads(raw_json)
            _in_memory_profiles[user_id] = parsed
            _in_memory_profile_updated_at[user_id] = updated_at
            return parsed
        except Exception as e:
            logger.warning(
                "user_profile_parse_failed user_id=%s exception_type=%s",
                user_id,
                type(e).__name__,
            )

    _in_memory_profiles.pop(user_id, None)
    _in_memory_profile_updated_at.pop(user_id, None)

    return _empty_profile()


def _empty_profile() -> Dict[str, Any]:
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
    created_at: Optional[float] = None,
) -> None:
    """Save an embedding vector for a message or memory item."""
    now = created_at if created_at is not None else time.time()
    vec_json = json.dumps(vector)

    query = """
        INSERT INTO message_embeddings (user_id, message_id, text, vector, created_at)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (user_id, message_id) WHERE message_id IS NOT NULL
        DO UPDATE SET
            text = excluded.text,
            vector = excluded.vector,
            created_at = excluded.created_at
    """
    _run_sql(query, (user_id, message_id, text, vec_json, now))
    cache = _in_memory_embeddings[user_id]
    if message_id is not None:
        cache[:] = [item for item in cache if item.get("message_id") != message_id]
    cache.append({
        "user_id": user_id,
        "message_id": message_id,
        "text": text,
        "vector": vector,
        "created_at": now,
    })


def db_prune_old_embeddings(days: int = 90) -> None:
    """Delete embeddings older than `days` to keep the table and scans small."""
    try:
        _run_sql("DELETE FROM message_embeddings WHERE created_at < %s", (time.time() - days * 86400,))
    except DatabaseOperationError:
        pass


def db_add_reminder(reminder_id: str, text: str, remind_at: float) -> bool:
    """Persist a reminder. Returns False if the DB write failed."""
    try:
        _run_sql(
            "INSERT INTO reminders (id, text, remind_at, sent) VALUES (%s, %s, %s, 0)",
            (reminder_id, text, remind_at),
        )
        return True
    except DatabaseOperationError:
        return False


def db_get_pending_reminders() -> List[Dict[str, Any]]:
    """Return reminders that have not been delivered yet."""
    rows = _run_sql("SELECT id, text, remind_at FROM reminders WHERE sent = 0", fetch="all") or []
    return [
        {"id": r["id"], "text": r["text"], "remind_at": r["remind_at"]} if isinstance(r, dict)
        else {"id": r[0], "text": r[1], "remind_at": r[2]}
        for r in rows
    ]


def db_mark_reminder_sent(reminder_id: str) -> None:
    _run_sql("UPDATE reminders SET sent = 1 WHERE id = %s", (reminder_id,))


def db_get_embeddings_for_user(
    user_id: int,
    limit: int = SEMANTIC_SEARCH_CANDIDATE_LIMIT,
) -> List[Dict[str, Any]]:
    """Load a bounded persistent embedding window for vector similarity search."""
    cleared_at = db_get_cleared_at(user_id)
    query = """
        SELECT id, message_id, text, vector, created_at
        FROM message_embeddings
        WHERE user_id = %s AND created_at > %s
        ORDER BY created_at DESC, id DESC
        LIMIT %s
    """
    safe_limit = max(1, min(int(limit), 10000))
    rows = _run_sql(query, (user_id, cleared_at, safe_limit), fetch="all")
    results = []
    if rows:
        for r in rows:
            if _USE_POSTGRES:
                mid, text, vec_raw, ts = r[1], r[2], r[3], r[4]
            else:
                mid, text, vec_raw, ts = r["message_id"], r["text"], r["vector"], r["created_at"]
            try:
                vec = json.loads(vec_raw) if isinstance(vec_raw, str) else vec_raw
                results.append({
                    "user_id": user_id,
                    "message_id": mid,
                    "text": text,
                    "vector": vec,
                    "created_at": ts,
                })
            except Exception as e:
                logger.warning("embedding_parse_failed user_id=%s exception_type=%s", user_id, type(e).__name__)

        _in_memory_embeddings[user_id] = list(reversed(results))
        return results

    return []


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
    safe_top_k = max(0, int(top_k))
    if safe_top_k == 0:
        return []
    embeddings = db_get_embeddings_for_user(user_id, limit=SEMANTIC_SEARCH_CANDIDATE_LIMIT)
    if not embeddings:
        return []

    scored = []
    for item in embeddings:
        vec = item.get("vector")
        if vec:
            score = cosine_similarity(query_vector, vec)
            if score >= threshold:
                scored.append((score, item))

    # Sort descending by similarity score, then keep one result per source
    # message so legacy duplicate embeddings cannot crowd out distinct memories.
    scored.sort(key=lambda x: x[0], reverse=True)
    results = []
    seen_message_ids = set()
    for score, item in scored:
        message_id = item.get("message_id")
        if message_id is not None:
            if message_id in seen_message_ids:
                continue
            seen_message_ids.add(message_id)
        results.append({
            "score": score,
            "text": item["text"],
            "created_at": item["created_at"],
            "message_id": message_id,
        })
        if len(results) >= safe_top_k:
            break
    return results
