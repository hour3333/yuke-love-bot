"""
Unit tests for Yuke's Love Bot (@rlsyukelinglingbot).
Verifies configuration, persistent storage, private-chat access,
memory clearing, logging, regex patterns, and milestone calculations.
"""

import os
import re
import sqlite3
import sys
import time
from contextlib import contextmanager
from datetime import date, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
import pytest

# Force test-only credentials and disable PostgreSQL before application imports.
os.environ["TELEGRAM_BOT_TOKEN"] = "123456:TEST_TOKEN"
os.environ["GEMINI_API_KEY"] = ""
os.environ["DATABASE_URL"] = ""
os.environ["OWNER_USER_ID"] = "5350669125"
os.environ["GIRLFRIEND_USER_ID"] = "1249877933"

import config
import database
import ai_service


@pytest.fixture(autouse=True)
def isolated_database(monkeypatch, tmp_path):
    """Give every test a fresh temporary SQLite database and no live AI client."""
    monkeypatch.setattr(database, "_USE_POSTGRES", False)
    monkeypatch.setattr(database, "_pg_pool", None)
    monkeypatch.setattr(database, "SQLITE_DB_PATH", str(tmp_path / "test-bot.db"))
    monkeypatch.setattr(ai_service, "gemini_client", None)
    for cache_name in (
        "_facts_cache",
        "_in_memory_messages",
        "_in_memory_moods",
        "_in_memory_memories",
        "_in_memory_summaries",
        "_in_memory_profiles",
        "_in_memory_profile_updated_at",
        "_in_memory_embeddings",
        "_user_last_seen",
    ):
        getattr(database, cache_name).clear()
    ai_service.chat_histories.clear()
    ai_service._chat_history_clear_cutoffs.clear()
    ai_service._chat_history_generations.clear()
    ai_service._user_last_msg_time.clear()
    ai_service._model_unhealthy_until.clear()
    ai_service._model_failure_streak.clear()
    if "bot" in sys.modules:
        # asyncio locks must not be reused across the event loops of different tests.
        sys.modules["bot"]._user_update_locks.clear()
    database.init_db()


def _mock_update(user_id, chat_type="private", chat_id=None):
    from unittest.mock import AsyncMock, MagicMock

    update = MagicMock()
    update.effective_user.id = user_id
    update.effective_user.full_name = "Test User"
    update.effective_user.username = "test_user"
    update.effective_chat.id = chat_id if chat_id is not None else user_id
    update.effective_chat.type = chat_type
    update.effective_message.reply_text = AsyncMock()
    update.effective_message.chat.send_action = AsyncMock()
    return update


def test_config_constants():
    """Verify core authorization IDs and settings."""
    assert config.LING_CHAT_ID == 1249877933
    assert config.YUKE_CHAT_ID == 5350669125
    assert config.LING_CHAT_ID in config.AUTHORIZED_CHAT_IDS
    assert config.YUKE_CHAT_ID in config.AUTHORIZED_CHAT_IDS
    assert config.TIMEZONE.zone == "Asia/Phnom_Penh"
    assert "gemini-3.6-flash" in config.GEMINI_MODELS


def test_database_persists_messages_in_isolated_sqlite():
    """Test normal SQLite-backed message saving and loading."""
    test_chat_id = 999999999
    database.db_save_message(test_chat_id, "user", "hello miu")
    database.db_save_message(test_chat_id, "model", "hey there!")

    history = database.db_load_recent_history(test_chat_id, limit=10)
    assert len(history) >= 2
    assert history[-2]["text"] == "hello miu"
    assert history[-1]["text"] == "hey there!"


def test_clear_memory_persistence():
    """
    Test Bug 1 fix: Verify that calling db_clear_user_history hides past messages
    from subsequent db_load_recent_history calls, while allowing new messages.
    """
    test_chat_id = 888888888
    # Save old messages
    database.db_save_message(test_chat_id, "user", "old message 1")
    database.db_save_message(test_chat_id, "model", "old reply 1")
    
    # Confirm they exist
    history_before = database.db_load_recent_history(test_chat_id)
    assert any(m["text"] == "old message 1" for m in history_before)

    # Perform clear
    time.sleep(0.01)
    database.db_clear_user_history(test_chat_id)

    # History immediately after clear should be empty
    history_after_clear = database.db_load_recent_history(test_chat_id)
    assert len(history_after_clear) == 0

    # New message saved after clear SHOULD be returned
    time.sleep(0.01)
    database.db_save_message(test_chat_id, "user", "new message after clear")
    history_after_new = database.db_load_recent_history(test_chat_id)
    assert len(history_after_new) == 1
    assert history_after_new[0]["text"] == "new message after clear"


def test_facts_caching():
    """Test fact saving and instantaneous in-memory caching."""
    test_chat_id = 777777777
    added = database.db_save_fact(test_chat_id, "Loves matcha latte")
    assert added is True

    facts = database.db_get_facts(test_chat_id)
    assert "Loves matcha latte" in facts

    database.db_clear_facts(test_chat_id)
    facts_after = database.db_get_facts(test_chat_id)
    assert len(facts_after) == 0


def test_mood_logging():
    """Test mood logging and retrieval."""
    test_chat_id = 666666666
    database.db_log_mood(test_chat_id, 5, "excited")
    summary = database.db_get_mood_summary(test_chat_id, days=1)
    assert len(summary) >= 1
    assert summary[-1]["score"] == 5
    assert summary[-1]["label"] == "excited"


def test_regex_patterns():
    """Verify regex patterns for PDF, 'how is ling', and relay messages."""
    # PDF patterns
    assert any(re.search(pat, "make a pdf for calculus notes") for pat in config.PDF_PATTERNS)
    assert any(re.search(pat, "pdf this") for pat in config.PDF_PATTERNS)
    assert any(re.search(pat, "export as a pdf") for pat in config.PDF_PATTERNS)

    # How is ling patterns
    assert any(re.search(pat, "how is ling doing") for pat in config.HOW_IS_LING_PATTERNS)
    assert any(re.search(pat, "how's my gf") for pat in config.HOW_IS_LING_PATTERNS)
    assert any(re.search(pat, "report on ling") for pat in config.HOW_IS_LING_PATTERNS)

    # Relay to Ling patterns
    relay_match = None
    for pat in config.RELAY_TO_LING_PATTERNS:
        m = re.search(pat, "tell ling I'm heading home now", re.IGNORECASE)
        if m:
            relay_match = m.group(1).strip()
            break
    assert relay_match == "I'm heading home now"


def test_pdf_text_cleaner():
    """Test unicode filtering for PDF generation."""
    text_with_emojis = "Hello Princess! 💕 You got this! 🌸 (Study Guide)"
    cleaned = ai_service.clean_pdf_text(text_with_emojis)
    # Characters with ord <= 0xFFFF are kept, high plane emojis filtered
    for ch in cleaned:
        assert ord(ch) <= 0xFFFF


def test_user_identity_detection():
    """Test requirement 1 & 2: get_user_role correctly distinguishes yuke, lingling, and unknown."""
    # 1. Owner account
    assert config.get_user_role(config.OWNER_USER_ID) == "yuke"
    assert config.get_user_role(5350669125) == "yuke"

    # 2. Girlfriend account
    assert config.get_user_role(config.GIRLFRIEND_USER_ID) == "lingling"
    assert config.get_user_role(1249877933) == "lingling"

    # 3. Third/unknown account
    assert config.get_user_role(9999999999) == "unknown"
    assert config.get_user_role(12345) == "unknown"
    assert config.get_user_role(None) == "unknown"


def test_access_control_three_accounts():
    """Test requirement 3 & 9: Verify owner, girlfriend, and unknown accounts access."""
    import asyncio
    import bot
    async def _test():
        handler_called = False

        @bot.private_authorized_only
        async def sample_handler(update, context):
            nonlocal handler_called
            handler_called = True

        # Scenario 1: Unknown user
        mock_unknown_update = _mock_update(9876543210)

        handler_called = False
        await sample_handler(mock_unknown_update, MagicMock())
        assert handler_called is False
        mock_unknown_update.effective_message.reply_text.assert_called_once_with(
            "Sorry, this is a private bot. ❤️"
        )

        # Scenario 2: Owner account
        mock_owner_update = _mock_update(config.OWNER_USER_ID)

        handler_called = False
        await sample_handler(mock_owner_update, MagicMock())
        assert handler_called is True
        mock_owner_update.effective_message.reply_text.assert_not_called()

        # Scenario 3: Girlfriend account
        mock_gf_update = _mock_update(config.GIRLFRIEND_USER_ID)

        handler_called = False
        await sample_handler(mock_gf_update, MagicMock())
        assert handler_called is True
        mock_gf_update.effective_message.reply_text.assert_not_called()

    asyncio.run(_test())


def test_dynamic_system_prompts():
    """Test dynamic system prompts per role."""
    prompt_yuke = config.get_system_prompt_for_role("yuke")
    assert "CURRENT SPEAKER: YUKE" in prompt_yuke or "texting you right now is YUKE" in prompt_yuke
    assert "treat her like the princess" not in prompt_yuke

    prompt_ling = config.get_system_prompt_for_role("lingling")
    assert "texting you right now is LINGLING" in prompt_ling
    assert "treat her like the princess" in prompt_ling

    prompt_unk = config.get_system_prompt_for_role("unknown")
    assert "Do NOT reveal private relationship information" in prompt_unk


def test_validate_and_sanitize_response():
    """Test post-processing validation guard preventing role and name confusion."""
    # Yuke texting: AI mistakenly produced Lingling or romantic phrases directed at Yuke
    bad_reply_1 = "Lingling, I had a little hiccup connecting to my thoughts, but never forget: Yuke loves you endlessly, and I'm right here whenever you need me 💕"
    sanitized_1 = ai_service.validate_and_sanitize_response(bad_reply_1, "yuke")
    assert "Lingling" not in sanitized_1
    assert "Yuke loves you" not in sanitized_1
    assert "Yuke" in sanitized_1

    bad_reply_2 = "Lingling, how are you doing today? Yuke loves you so much!"
    sanitized_2 = ai_service.validate_and_sanitize_response(bad_reply_2, "yuke")
    assert "Lingling" not in sanitized_2
    assert "Yuke loves you" not in sanitized_2

    # Lingling texting: AI mistakenly called her Yuke or bro
    bad_reply_3 = "Hey Yuke, what's up bro! How's it going?"
    sanitized_3 = ai_service.validate_and_sanitize_response(bad_reply_3, "lingling")
    assert "bro" not in sanitized_3
    assert "Hey Yuke" not in sanitized_3
    assert "Lingling" in sanitized_3


def test_chat_histories_per_user_isolation():
    """Verify chat histories are separated per user ID."""
    hist_yuke = ai_service.get_chat_history(config.OWNER_USER_ID)
    hist_ling = ai_service.get_chat_history(config.GIRLFRIEND_USER_ID)
    assert hist_yuke is not hist_ling

    hist_yuke.append({"role": "user", "text": "test yuke message"})
    assert not any(m["text"] == "test yuke message" for m in hist_ling)


def test_fallback_response_for_yuke_on_exception():
    """Verify companion response error fallback treats Yuke as Yuke, never as Lingling."""
    import asyncio
    from unittest.mock import patch

    async def _test():
        with patch("ai_service.generate_gemini_response", side_effect=Exception("API timeout")):
            reply = await ai_service.generate_companion_response(
                chat_id=config.OWNER_USER_ID,
                user_message="hi",
                user_id=config.OWNER_USER_ID,
            )
            assert "Lingling" not in reply
            assert "Yuke loves you" not in reply
            assert "Yuke" in reply

    asyncio.run(_test())


def test_yuke_hi_scenario_with_mocked_gemini():
    """Verify Yuke saying 'hi' receives system_instruction for Yuke and sanitizes hallucinations."""
    import asyncio
    from unittest.mock import patch, AsyncMock

    async def _test():
        mock_generate = AsyncMock(return_value="Hey Yuke! What's going on bro?")
        with patch("ai_service.generate_gemini_response", mock_generate):
            reply = await ai_service.generate_companion_response(
                chat_id=config.OWNER_USER_ID,
                user_message="hi",
                user_id=config.OWNER_USER_ID,
            )
            # Verify system instruction was passed as SYSTEM_PROMPT_YUKE
            call_kwargs = mock_generate.call_args[1]
            assert "system_instruction" in call_kwargs
            assert "CURRENT SPEAKER: YUKE" in call_kwargs["system_instruction"] or "texting you right now is YUKE" in call_kwargs["system_instruction"]
            assert "Lingling" not in reply
            assert "Yuke" in reply

        # Even if Gemini hallucinates "Lingling", sanitizer prevents it from reaching Yuke
        mock_hallucinating = AsyncMock(return_value="Lingling, I was just thinking of you! Yuke loves you endlessly 💕")
        with patch("ai_service.generate_gemini_response", mock_hallucinating):
            reply2 = await ai_service.generate_companion_response(
                chat_id=config.OWNER_USER_ID,
                user_message="hi",
                user_id=config.OWNER_USER_ID,
            )
            assert "Lingling" not in reply2
            assert "Yuke loves you" not in reply2

    asyncio.run(_test())


def test_lingling_hi_scenario_with_mocked_gemini():
    """Verify Lingling saying 'hi' receives system_instruction for Lingling."""
    import asyncio
    from unittest.mock import patch, AsyncMock

    async def _test():
        mock_generate = AsyncMock(return_value="Hey Lingling 💕 How is your day going?")
        with patch("ai_service.generate_gemini_response", mock_generate):
            reply = await ai_service.generate_companion_response(
                chat_id=config.GIRLFRIEND_USER_ID,
                user_message="hi",
                user_id=config.GIRLFRIEND_USER_ID,
            )
            call_kwargs = mock_generate.call_args[1]
            assert "system_instruction" in call_kwargs
            assert "texting you right now is LINGLING" in call_kwargs["system_instruction"]
            assert "bro" not in reply
            assert "Lingling" in reply

    asyncio.run(_test())


def test_is_query_about_ling():
    """Verify natural language queries about Ling are detected without slash commands."""
    assert ai_service.is_query_about_ling("what was ling talking about today?") is True
    assert ai_service.is_query_about_ling("What did she ask me?") is True
    assert ai_service.is_query_about_ling("what did she say about her business?") is True
    assert ai_service.is_query_about_ling("what did lingling say") is True
    assert ai_service.is_query_about_ling("what are her plans for tomorrow") is True
    assert ai_service.is_query_about_ling("did ling mention any problems?") is True
    assert ai_service.is_query_about_ling("tell me what she said yesterday") is True
    assert ai_service.is_query_about_ling("summarize her messages") is True
    assert ai_service.is_query_about_ling("what did she text") is True
    assert ai_service.is_query_about_ling("how is ling doing today?") is True
    assert ai_service.is_query_about_ling("What happened on Lingling's birthday?") is True
    assert ai_service.is_query_about_ling("What did I tell you about her business?") is True

    # Relays and general messages should NOT trigger
    assert ai_service.is_query_about_ling("tell ling I love her") is False
    assert ai_service.is_query_about_ling("tell ling that I will be late") is False
    assert ai_service.is_query_about_ling("hi bot how are you") is False
    assert ai_service.is_query_about_ling("write a python script") is False


def test_analyze_and_store_ling_memory_mocked():
    """Verify background task parses categories and saves to important_memories table."""
    import asyncio
    from unittest.mock import patch, AsyncMock

    mock_extraction = (
        "CATEGORY: plan | CONTENT: Has an accounting quiz on Thursday afternoon\n"
        "CATEGORY: problem | CONTENT: Laptop charger stopped working\n"
        "CATEGORY: topic | CONTENT: Discussing university exams"
    )

    async def _test():
        test_user_id = 987654321
        test_msg = "My laptop charger broke and I have an accounting quiz this Thursday"

        with patch("ai_service.generate_gemini_response", AsyncMock(return_value=mock_extraction)):
            await ai_service.analyze_and_store_ling_memory(test_msg, test_user_id)

        memories = database.db_get_memories_for_user(test_user_id)
        assert len(memories) >= 3

        types = [m["memory_type"] for m in memories]
        contents = [m["content"] for m in memories]
        assert "plan" in types
        assert "problem" in types
        assert "topic" in types
        assert any("accounting quiz" in c for c in contents)
        assert any("Laptop charger" in c for c in contents)
        # Original text preserved
        assert all(m["original_text"] == test_msg for m in memories)

    asyncio.run(_test())


def test_answer_yuke_query_grounded_and_no_fabrication():
    """Verify Yuke query retrieval is grounded on DB records and never invents missing information."""
    import asyncio
    from unittest.mock import patch, AsyncMock

    async def _test():
        # Scenario 1: No recorded messages from Ling
        database.db_clear_user_history(config.GIRLFRIEND_USER_ID)
        database._in_memory_memories[config.GIRLFRIEND_USER_ID].clear()
        database._in_memory_summaries[config.GIRLFRIEND_USER_ID].clear()

        with patch("ai_service.db_search_messages_by_date", return_value=[]), \
             patch("ai_service.db_get_recent_messages_with_dates", return_value=[]), \
             patch("ai_service.db_get_memories_for_user", return_value=[]), \
             patch("ai_service.db_get_recent_summaries", return_value=[]):
            empty_ans = await ai_service.answer_yuke_query_about_ling(
                "what did ling say today?", config.OWNER_USER_ID
            )
            assert "Lingling hasn't texted me yet or there are no recorded messages" in empty_ans

        # Scenario 2: Ling discussed exams, Yuke asks about business
        mock_messages = [
            {"id": 1, "role": "user", "text": "I spent all day studying biology", "created_at": time.time(), "date_str": "2026-09-23"}
        ]
        mock_memories = [
            {"memory_type": "topic", "date_str": "2026-09-23", "content": "Studying biology", "original_text": "I spent all day studying biology"}
        ]

        expected_reply = "Ling hasn't mentioned anything about her business in our chats recently bro. She only talked about studying biology."
        mock_gen = AsyncMock(return_value=expected_reply)

        with patch("ai_service.db_search_messages_by_date", return_value=mock_messages), \
             patch("ai_service.db_get_recent_messages_with_dates", return_value=mock_messages), \
             patch("ai_service.db_get_long_term_memories", return_value=[
                 {
                     "content": m["content"], "category": m["memory_type"], "fact_key": "studying_biology",
                     "entity_key": f"user:{config.GIRLFRIEND_USER_ID}", "importance": 0.6, "confidence": 0.7,
                     "last_seen": time.time(), "updated_at": time.time(),
                 }
                 for m in mock_memories
             ]), \
             patch("ai_service.db_get_recent_summaries", return_value=[]), \
             patch("ai_service.generate_gemini_response", mock_gen):
            
            ans = await ai_service.answer_yuke_query_about_ling(
                "what did she say about her business?", config.OWNER_USER_ID
            )
            prompt_sent = mock_gen.call_args[0][0]
            assert "Studying biology" in prompt_sent
            assert "ZERO-FABRICATION" in prompt_sent
            assert ans == expected_reply

    asyncio.run(_test())


def test_user_registration_in_database():
    """Verify user registration records user_id, role, display_name in the database."""
    test_uid = 11223344
    database.db_record_user(test_uid, "lingling", "Ling Ling")
    user = database.db_get_user(test_uid)
    assert user is not None
    assert user["user_id"] == test_uid
    assert user["role"] == "lingling"
    assert user["display_name"] == "Ling Ling"


def test_sqlite_memory_tables_persistence():
    """Verify SQLite persistence for messages, structured memories, and daily summaries."""
    test_user_id = 77112233
    d_str = config.get_cambodia_date()

    # 1. Message saving with message_id and date_str
    database.db_save_message(test_user_id, "user", "I need to prepare for my finance exam", message_id=12345, date_str=d_str)
    database.db_save_message(test_user_id, "model", "You can do it!", message_id=12346, date_str=d_str)

    by_date = database.db_search_messages_by_date(test_user_id, d_str)
    assert len(by_date) >= 2
    assert any("finance exam" in m["text"] for m in by_date)

    by_kw = database.db_search_messages_by_keyword(test_user_id, "finance")
    assert len(by_kw) >= 1
    assert "finance exam" in by_kw[0]["text"]

    # 2. Structured memory items with original text
    saved_mem = database.db_save_memory_item(
        user_id=test_user_id,
        memory_type="plan",
        content="Finance exam coming up",
        original_text="I need to prepare for my finance exam",
        date_str=d_str,
    )
    assert saved_mem is True
    mems = database.db_get_memories_for_user(test_user_id, memory_type="plan")
    assert len(mems) >= 1
    assert mems[0]["content"] == "Finance exam coming up"
    assert mems[0]["original_text"] == "I need to prepare for my finance exam"

    # 3. Daily summary persistence
    database.db_save_or_update_summary(
        user_id=test_user_id,
        date_str=d_str,
        summary="Lingling studied for finance exam.",
        topics="finance, exam, study",
    )
    summaries = database.db_get_recent_summaries(test_user_id)
    assert len(summaries) >= 1
    assert any(s["date_str"] == d_str and "finance exam" in s["summary"] for s in summaries)


def test_cambodia_timezone_formatting():
    """Verify Cambodia timezone calculations."""
    d = config.get_cambodia_date()
    assert len(d) == 10
    assert d[4] == "-" and d[7] == "-"

    t = config.format_cambodia_time(time.time())
    assert len(t) >= 16
    assert ":" in t
    assert "M" in t  # AM or PM


def test_cosine_similarity():
    """Verify cosine similarity calculation between vectors."""
    v1 = [1.0, 0.0, 0.0]
    v2 = [1.0, 0.0, 0.0]
    v3 = [0.0, 1.0, 0.0]
    v4 = [0.7071, 0.7071, 0.0]

    assert abs(database.cosine_similarity(v1, v2) - 1.0) < 1e-4
    assert abs(database.cosine_similarity(v1, v3) - 0.0) < 1e-4
    assert abs(database.cosine_similarity(v1, v4) - 0.7071) < 1e-3
    assert database.cosine_similarity([], []) == 0.0
    assert database.cosine_similarity([1, 2], [1]) == 0.0


def test_embeddings_persistence_and_search():
    """Verify storing vector embeddings and performing similarity search."""
    uid = 99887766
    v_finance = [1.0, 0.0, 0.0]
    v_exam = [0.9, 0.1, 0.0]
    v_boba = [0.0, 1.0, 0.0]

    database.db_save_embedding(uid, "I have a finance exam on Tuesday", v_finance, message_id=101)
    database.db_save_embedding(uid, "Getting ready for accounting test", v_exam, message_id=102)
    database.db_save_embedding(uid, "I want some matcha boba tea", v_boba, message_id=103)

    # Search for something close to finance
    query_vec = [0.95, 0.05, 0.0]
    results = database.db_search_similar_messages(uid, query_vec, top_k=2, threshold=0.5)

    assert len(results) >= 2
    assert "finance exam" in results[0]["text"]
    assert results[0]["score"] > 0.8
    # Boba should not appear or have low score
    assert all("matcha" not in r["text"] for r in results)


def test_user_profile_persistence():
    """Verify user profile saving and loading in SQLite database."""
    uid = 44556677
    profile_data = {
        "favorite_things": ["matcha latte", "croissants"],
        "ongoing_topics": ["accounting exam prep"],
        "recurring_concerns": ["feeling sleepy early"],
    }
    database.db_save_user_profile(uid, profile_data)

    loaded = database.db_get_user_profile(uid)
    assert loaded["favorite_things"] == ["matcha latte", "croissants"]
    assert loaded["ongoing_topics"] == ["accounting exam prep"]
    assert loaded["recurring_concerns"] == ["feeling sleepy early"]


def test_extract_text_from_response():
    """Verify extract_text_from_response safely parses candidate text and ignores thinking parts."""
    from unittest.mock import MagicMock

    # 1. Normal response with text
    part_mock = MagicMock()
    part_mock.text = "Hello world!"
    del part_mock.thought  # Not a thought

    cand_mock = MagicMock()
    cand_mock.content.parts = [part_mock]

    resp_mock = MagicMock()
    resp_mock.candidates = [cand_mock]
    resp_mock.text = "Hello world!"

    assert ai_service.extract_text_from_response(resp_mock) == "Hello world!"

    # 2. Response with thinking parts followed by actual response
    thought_mock = MagicMock()
    thought_mock.thought = True
    thought_mock.text = "Thinking about user intent..."

    text_mock = MagicMock()
    text_mock.thought = False
    text_mock.text = "The actual answer to the question."

    cand2 = MagicMock()
    cand2.content.parts = [thought_mock, text_mock]
    resp2 = MagicMock()
    resp2.candidates = [cand2]
    resp2.text = None

    assert ai_service.extract_text_from_response(resp2) == "The actual answer to the question."

    # 3. None response
    assert ai_service.extract_text_from_response(None) == ""


def test_analyze_ling_message_holistically():
    """Verify analyze_ling_message_holistically processes emotions, distress, facts, and profile in one shot."""
    import asyncio
    from unittest.mock import patch, AsyncMock, MagicMock

    uid = 33445566
    json_response = """```json
    {
        "emotional_state": {"score": 2, "label": "stressed", "reason": "Exam preparation stress"},
        "distress": {"is_distressed": true, "urgency": "medium", "summary": "She is overwhelmed studying for accounting"},
        "facts": ["Lingling has an accounting exam on Friday", "She stayed up late studying"],
        "memories": [
            {"type": "plan", "content": "Studying for accounting exam until Friday"},
            {"type": "problem", "content": "Overwhelmed with chapter 5 material"}
        ],
        "profile_updates": {
            "favorite_things": [],
            "ongoing_topics": ["accounting exam"],
            "recurring_concerns": ["exam anxiety"]
        }
    }
    ```"""

    mock_generate = AsyncMock(return_value=json_response)
    mock_bot = MagicMock()
    mock_bot.send_message = AsyncMock()

    with patch("ai_service.generate_gemini_response", mock_generate), \
         patch("ai_service.embed_and_save_message_async", AsyncMock()):

        asyncio.run(ai_service.analyze_ling_message_holistically(
            ling_message="I'm so stressed about this accounting exam chapter 5",
            user_id=uid,
            bot=mock_bot
        ))

        # Everything learned lands in the single canonical store, tagged by category.
        ltm = database.db_get_long_term_memories(uid)
        by_category = {}
        for m in ltm:
            by_category.setdefault(m["category"], []).append(m["content"])
        assert any("accounting exam on Friday" in c for c in by_category.get("general", []))
        assert any("chapter 5" in c for c in by_category.get("problem", []))
        assert any("until Friday" in c for c in by_category.get("plan", []))
        assert any("accounting exam" in c for c in by_category.get("ongoing_topic", []))
        assert any("exam anxiety" in c for c in by_category.get("concern", []))
        # Plans/problems outrank small talk.
        importance = {m["category"]: m["importance"] for m in ltm}
        assert importance["problem"] > importance["ongoing_topic"]

        # Legacy tables are no longer written.
        assert database.db_get_facts(uid) == []
        assert database.db_get_memories_for_user(uid) == []
        assert not database.db_get_user_profile(uid).get("ongoing_topics")


def test_private_authorization_requires_user_and_private_chat():
    import asyncio
    import bot

    async def _test():
        allowed = _mock_update(config.OWNER_USER_ID, "private")
        allowed_calls = []

        @bot.private_authorized_only
        async def sample_handler(update, context):
            allowed_calls.append(update.effective_user.id)

        await sample_handler(allowed, MagicMock())
        assert allowed_calls == [config.OWNER_USER_ID]
        allowed.effective_message.reply_text.assert_not_called()

        for user_id, chat_type in (
            (config.OWNER_USER_ID, "group"),
            (config.OWNER_USER_ID, "supergroup"),
            (config.OWNER_USER_ID, "channel"),
            (9876543210, "private"),
            (9876543210, "group"),
        ):
            denied = _mock_update(user_id, chat_type, chat_id=-100123)
            await sample_handler(denied, MagicMock())
            assert denied.effective_message.reply_text.call_count == 1
            response = denied.effective_message.reply_text.call_args.args[0]
            if chat_type != "private":
                assert response == bot.PRIVATE_CHAT_ONLY_MESSAGE
            else:
                assert response == "Sorry, this is a private bot. ❤️"

        assert allowed_calls == [config.OWNER_USER_ID]

    asyncio.run(_test())


def test_clear_timestamp_never_moves_backwards(monkeypatch):
    user_id = config.OWNER_USER_ID
    database.db_clear_user_history(user_id)
    first_clear = database.db_get_cleared_at(user_id)

    monkeypatch.setattr(database.time, "time", lambda: first_clear - 10)
    database.db_clear_user_history(user_id)

    assert database.db_get_cleared_at(user_id) == first_clear


def test_history_load_finishing_after_clear_does_not_repopulate_stale_cache(monkeypatch):
    import asyncio
    import threading

    user_id = config.GIRLFRIEND_USER_ID
    stale_text = "synthetic stale history cache marker"
    database.db_save_message(user_id, "user", stale_text, created_at=time.time() - 60)

    started = threading.Event()
    release = threading.Event()
    original_load = ai_service.db_load_recent_history
    load_count = 0

    def _delayed_load(chat_id, limit):
        nonlocal load_count
        load_count += 1
        if load_count == 1:
            started.set()
            if not release.wait(timeout=2):
                raise TimeoutError("synthetic history loader timed out")
            return [{"role": "user", "text": stale_text}]
        return original_load(chat_id, limit)

    monkeypatch.setattr(ai_service, "db_load_recent_history", _delayed_load)

    async def _load_during_clear():
        load_task = asyncio.create_task(ai_service.get_chat_history_async(user_id))
        assert await asyncio.to_thread(started.wait, 1)
        await asyncio.to_thread(database.db_clear_user_history, user_id)
        ai_service.invalidate_chat_history(user_id)
        release.set()
        result = await load_task
        assert result == []

    asyncio.run(_load_during_clear())
    assert stale_text not in str(ai_service.chat_histories[user_id])


def test_failed_ling_query_does_not_return_messages_cleared_during_generation(monkeypatch):
    import asyncio

    created_at = time.time()
    today = config.get_cambodia_date(created_at)
    database.db_save_message(
        config.GIRLFRIEND_USER_ID,
        "user",
        "synthetic pre-clear history marker",
        date_str=today,
        created_at=created_at - 10,
    )

    async def _clear_then_fail(*args, **kwargs):
        await asyncio.to_thread(database.db_clear_user_history, config.GIRLFRIEND_USER_ID)
        raise RuntimeError("synthetic provider error")

    monkeypatch.setattr(ai_service, "generate_gemini_response", _clear_then_fail)

    with pytest.raises(ai_service.RequestClearedError):
        asyncio.run(
            ai_service.answer_yuke_query_about_ling(
                "What did Ling say today?",
                config.OWNER_USER_ID,
                created_at=created_at,
            )
        )


def test_sqlite_database_file_has_private_permissions():
    if os.name != "posix":
        pytest.skip("POSIX file permissions are not available")

    assert os.stat(database.SQLITE_DB_PATH).st_mode & 0o777 == 0o600
    db_dir = os.path.dirname(database.SQLITE_DB_PATH)
    assert os.stat(db_dir).st_mode & 0o777 == 0o700


def test_http_transport_request_logs_do_not_run_at_info_level():
    import logging
    import bot

    assert bot.logger.name == bot.__name__
    assert logging.getLogger("httpx").getEffectiveLevel() >= logging.WARNING
    assert logging.getLogger("httpcore").getEffectiveLevel() >= logging.WARNING


def test_owner_relay_is_not_recorded_as_a_message_from_ling(monkeypatch):
    import asyncio
    import bot

    relay_text = "synthetic relay content marker"

    async def _test():
        update = _mock_update(config.OWNER_USER_ID)
        update.effective_message.text = "yes"
        context = MagicMock()
        context.user_data = {"pending_relay": relay_text}
        context.bot.send_message = AsyncMock()
        generated = AsyncMock(return_value="synthetic generated reply")
        monkeypatch.setattr(bot, "generate_companion_response", generated)

        await bot.handle_message(update, context)

        generated.assert_awaited_once()
        assert generated.await_args.kwargs["save_to_history"] is False
        context.bot.send_message.assert_awaited_once()
        stored = database.db_load_recent_history(config.GIRLFRIEND_USER_ID)
        assert stored == [{"role": "model", "text": "synthetic generated reply"}]
        assert relay_text not in str(stored)
        assert database.db_get_embeddings_for_user(config.GIRLFRIEND_USER_ID) == []

    asyncio.run(_test())


def test_relay_parsing_preserves_original_capitalization():
    import asyncio
    import bot

    relay_text = "MiXeD ProperName API"

    async def _test():
        owner_update = _mock_update(config.OWNER_USER_ID)
        owner_update.effective_message.text = f'Tell Ling "{relay_text}"'
        owner_context = MagicMock()
        owner_context.user_data = {}
        await bot.handle_message(owner_update, owner_context)
        assert owner_context.user_data["pending_relay"] == relay_text

        ling_update = _mock_update(config.GIRLFRIEND_USER_ID)
        ling_update.effective_message.text = f'Tell Yuke "{relay_text}"'
        ling_context = MagicMock()
        ling_context.user_data = {}
        ling_context.bot.send_message = AsyncMock()
        await bot.handle_message(ling_update, ling_context)
        assert ling_context.user_data["pending_relay_to_yuke"] == relay_text
        ling_context.bot.send_message.assert_not_awaited()  # asks first

        ling_update.effective_message.text = "yes"
        await bot.handle_message(ling_update, ling_context)
        assert relay_text in ling_context.bot.send_message.await_args.kwargs["text"]

    asyncio.run(_test())


def test_distress_alert_does_not_forward_original_message(monkeypatch):
    import asyncio

    original_text = "synthetic distress message marker"
    fake_bot = MagicMock()
    fake_bot.send_message = AsyncMock()
    monkeypatch.setattr(ai_service, "last_distress_alert_time", 0.0)
    monkeypatch.setattr(
        ai_service,
        "generate_gemini_response",
        AsyncMock(return_value="DISTRESSED: YES\nSUMMARY: She seems stressed."),
    )

    asyncio.run(
        ai_service.detect_and_report_ling_distress(
            fake_bot,
            original_text,
            created_at=time.time(),
        )
    )

    fake_bot.send_message.assert_awaited_once()
    alert_text = fake_bot.send_message.await_args.kwargs["text"]
    assert original_text not in alert_text
    assert "private check-in" in alert_text


def test_holistic_distress_alert_does_not_forward_original_message(monkeypatch):
    import asyncio

    original_text = "synthetic holistic distress marker"
    fake_bot = MagicMock()
    fake_bot.send_message = AsyncMock()
    result = (
        '{"emotional_state":{"score":2,"label":"stressed"},'
        '"distress":{"is_distressed":true,"summary":"She seems stressed."},'
        '"facts":[],"memories":[],"profile_updates":{"favorite_things":[],'
        '"ongoing_topics":[],"recurring_concerns":[]}}'
    )
    monkeypatch.setattr(ai_service, "last_distress_alert_time", 0.0)
    monkeypatch.setattr(ai_service, "generate_gemini_response", AsyncMock(return_value=result))

    asyncio.run(
        ai_service.analyze_ling_message_holistically(
            original_text,
            config.GIRLFRIEND_USER_ID,
            fake_bot,
            created_at=time.time(),
        )
    )

    fake_bot.send_message.assert_awaited_once()
    alert_text = fake_bot.send_message.await_args.kwargs["text"]
    assert original_text not in alert_text
    assert "private check-in" in alert_text


def test_scheduled_greeting_is_suppressed_when_clear_occurs_during_generation(monkeypatch):
    import asyncio
    import bot

    fake_bot = MagicMock()
    fake_bot.send_message = AsyncMock()

    async def _clear_before_return(*args, **kwargs):
        assert kwargs["clear_cutoffs"][config.GIRLFRIEND_USER_ID] >= 0
        database.db_clear_user_history(config.GIRLFRIEND_USER_ID)
        return "synthetic stale scheduled reply"

    monkeypatch.setattr(bot, "generate_companion_response", _clear_before_return)
    asyncio.run(bot.send_good_morning(fake_bot))

    fake_bot.send_message.assert_not_awaited()


def test_failed_pdf_write_removes_temporary_file(monkeypatch, tmp_path):
    import asyncio
    import ai_service

    paths = []
    real_named_temporary_file = ai_service.tempfile.NamedTemporaryFile

    def _tracked_temp_file(*args, **kwargs):
        tmp = real_named_temporary_file(*args, dir=tmp_path, **kwargs)
        paths.append(tmp.name)
        return tmp

    class _FailingPDF:
        def set_margins(self, *args): pass
        def set_auto_page_break(self, *args, **kwargs): pass
        def add_page(self): pass
        def set_font(self, *args, **kwargs): pass
        def multi_cell(self, *args, **kwargs): pass
        def ln(self, *args): pass
        def set_draw_color(self, *args): pass
        def line(self, *args): pass
        def get_y(self): return 0
        def output(self, *args): raise OSError("synthetic write failure")

    monkeypatch.setattr(ai_service.tempfile, "NamedTemporaryFile", _tracked_temp_file)
    monkeypatch.setitem(sys.modules, "fpdf", SimpleNamespace(FPDF=_FailingPDF))
    monkeypatch.setattr(ai_service, "ensure_font", AsyncMock(return_value=False))

    with pytest.raises(OSError, match="synthetic write failure"):
        asyncio.run(
            ai_service.create_and_send_pdf(
                MagicMock(),
                config.OWNER_USER_ID,
                "synthetic title",
                "synthetic content",
            )
        )

    assert paths
    assert all(not os.path.exists(path) for path in paths)


def test_cancelled_pdf_write_removes_completed_temporary_file(monkeypatch, tmp_path):
    import asyncio
    import threading
    import ai_service

    paths = []
    started = threading.Event()
    release = threading.Event()
    real_named_temporary_file = ai_service.tempfile.NamedTemporaryFile

    def _tracked_temp_file(*args, **kwargs):
        tmp = real_named_temporary_file(*args, dir=tmp_path, **kwargs)
        paths.append(tmp.name)
        return tmp

    class _BlockingPDF:
        def set_margins(self, *args): pass
        def set_auto_page_break(self, *args, **kwargs): pass
        def add_page(self): pass
        def set_font(self, *args, **kwargs): pass
        def multi_cell(self, *args, **kwargs): pass
        def ln(self, *args): pass
        def set_draw_color(self, *args): pass
        def line(self, *args): pass
        def get_y(self): return 0
        def output(self, path):
            started.set()
            if not release.wait(timeout=2):
                raise TimeoutError("synthetic PDF writer timed out")
            with open(path, "wb") as output_file:
                output_file.write(b"synthetic PDF")

    monkeypatch.setattr(ai_service.tempfile, "NamedTemporaryFile", _tracked_temp_file)
    monkeypatch.setitem(sys.modules, "fpdf", SimpleNamespace(FPDF=_BlockingPDF))
    monkeypatch.setattr(ai_service, "ensure_font", AsyncMock(return_value=False))

    async def _cancel_during_write():
        task = asyncio.create_task(
            ai_service.create_and_send_pdf(
                MagicMock(),
                config.OWNER_USER_ID,
                "synthetic title",
                "synthetic content",
            )
        )
        assert await asyncio.to_thread(started.wait, 1)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.05)

    asyncio.run(_cancel_during_write())

    assert paths
    assert all(not os.path.exists(path) for path in paths)


def test_message_body_is_not_written_to_logs(caplog):
    import asyncio
    import bot
    from unittest.mock import patch

    private_text = "private log sentinel cobalt"
    update = _mock_update(config.OWNER_USER_ID)
    update.effective_message.text = private_text
    update.effective_message.message_id = 44
    ai_service._user_last_msg_time[config.OWNER_USER_ID] = time.monotonic()

    async def _test():
        with patch("bot.generate_companion_response", AsyncMock(return_value="safe reply")):
            await bot.handle_message(update, MagicMock())

    caplog.set_level("INFO")
    asyncio.run(_test())
    assert private_text not in caplog.text
    assert "message_received" in caplog.text


def test_database_failures_raise_without_memory_fallback(monkeypatch, caplog):
    @contextmanager
    def failed_connection():
        raise sqlite3.OperationalError("private database failure sentinel")
        yield

    monkeypatch.setattr(database, "_db_connection", failed_connection)
    user_id = 845678901
    secret_text = "private database message sentinel"

    with pytest.raises(database.DatabaseOperationError):
        database.db_save_message(user_id, "user", secret_text)
    assert database._in_memory_messages[user_id] == []
    assert secret_text not in caplog.text

    with pytest.raises(database.DatabaseInitializationError):
        database.init_db()
    assert "private database failure sentinel" not in caplog.text


def test_long_term_memory_survives_storage_reinitialization():
    user_id = config.GIRLFRIEND_USER_ID
    database.db_save_long_term_memory(
        user_id,
        "person:lingling",
        "date",
        "birthday",
        "Lingling's birthday is January 6",
        related_entities=["person:lingling"],
        importance=0.95,
        confidence=0.9,
    )

    # Re-running schema initialization simulates rebuilding the storage layer;
    # retrieval must come from the temporary SQLite file, not a Python cache.
    database.init_db()
    records = database.db_get_long_term_memories(user_id)
    assert len(records) == 1
    assert records[0]["fact_key"] == "birthday"
    assert records[0]["content"] == "Lingling's birthday is January 6"


def test_semantic_memory_context_retrieves_birthday_from_different_wording(monkeypatch):
    import asyncio

    user_id = config.OWNER_USER_ID
    source_text = "Lingling's birthday is January 6"
    timestamp = time.time() - 86400
    database.db_save_message(user_id, "user", source_text, message_id=7001, created_at=timestamp)
    database.db_save_embedding(user_id, source_text, [1.0, 0.0, 0.0], message_id=7001, created_at=timestamp)
    database.db_save_long_term_memory(
        user_id,
        "person:lingling",
        "date",
        "birthday",
        source_text,
        related_entities=["person:lingling"],
        importance=0.95,
        confidence=0.9,
        created_at=timestamp,
    )
    monkeypatch.setattr(ai_service, "get_embedding", AsyncMock(return_value=[0.99, 0.01, 0.0]))

    context = asyncio.run(ai_service.build_memory_context(user_id, "When is her birthday?", max_tokens=350))
    assert "January 6" in context
    assert "[current fact]" in context


def test_repeated_long_term_facts_merge_metadata_without_duplicates():
    user_id = config.OWNER_USER_ID
    database.db_save_long_term_memory(
        user_id, "user:5350669125", "general", "favorite_color",
        "Yuke's favorite color is white", importance=0.7, confidence=0.6,
        created_at=1000.0,
    )
    database.db_save_long_term_memory(
        user_id, "user:5350669125", "preference", "favorite_color",
        "Yuke likes the color white", importance=0.8, confidence=0.8,
        created_at=2000.0,
    )

    records = database.db_get_long_term_memories(user_id)
    assert len(records) == 1
    assert records[0]["content"] == "Yuke's favorite color is white"
    assert records[0]["mention_count"] == 2
    assert records[0]["confidence"] > 0.8
    assert records[0]["first_seen"] == 1000.0
    assert records[0]["last_seen"] == 2000.0


def test_explicit_memory_correction_replaces_current_value_and_keeps_previous():
    user_id = config.OWNER_USER_ID
    database.db_save_long_term_memory(
        user_id, "user:5350669125", "general", "favorite_color",
        "Yuke's favorite color is white", importance=0.8, confidence=0.8,
        created_at=1000.0,
    )
    database.db_save_long_term_memory(
        user_id, "user:5350669125", "preference", "favorite_color",
        "Yuke's favorite color is black", importance=0.9, confidence=0.95,
        explicit_correction=True, created_at=2000.0,
    )

    records = database.db_get_long_term_memories(user_id)
    assert len(records) == 1
    assert records[0]["content"] == "Yuke's favorite color is black"
    assert records[0]["previous_content"] == "Yuke's favorite color is white"


def test_memory_extractor_uses_current_fact_to_recognize_new_value(monkeypatch):
    import asyncio

    user_id = config.OWNER_USER_ID
    database.db_save_long_term_memory(
        user_id, f"user:{user_id}", "preference", "favorite_color",
        "Yuke's favorite color is white", importance=0.9, confidence=0.9,
        created_at=time.time() - 100,
    )
    generation = AsyncMock(return_value=(
        '{"memories":[{"entity":"self","category":"preference",'
        '"key":"favorite_color","content":"Yuke\'s favorite color is black",'
        '"importance":0.9,"confidence":0.95,"explicit_correction":true}]}'
    ))
    monkeypatch.setattr(ai_service, "generate_gemini_response", generation)

    asyncio.run(ai_service.extract_and_save_facts(
        user_id,
        "My favorite color is black",
        user_id=user_id,
        source_message_id=7331,
    ))

    prompt = generation.call_args.args[0]
    assert "white" in prompt
    records = database.db_get_long_term_memories(user_id)
    assert len(records) == 1
    assert records[0]["content"] == "Yuke's favorite color is black"
    assert records[0]["previous_content"] == "Yuke's favorite color is white"


def test_retrieval_ranks_relevant_old_birthday_above_recent_unrelated_facts(monkeypatch):
    import asyncio

    user_id = config.OWNER_USER_ID
    now = time.time()
    records = [
        ("date", "birthday", "Lingling's birthday is January 6", "person:lingling", now - 180 * 86400),
        ("education", "university", "Lingling studies at the Royal University of Phnom Penh", "person:lingling", now),
        ("general", "programming", "Yuke is learning Python programming", "user:5350669125", now),
        ("preference", "favorite_food", "Lingling likes spicy noodles", "person:lingling", now),
    ]
    for category, key, content, entity, timestamp in records:
        database.db_save_long_term_memory(
            user_id,
            entity,
            category,
            key,
            content,
            related_entities=[entity],
            importance=0.9,
            confidence=0.9,
            created_at=timestamp,
        )
    monkeypatch.setattr(ai_service, "get_embedding", AsyncMock(return_value=[]))

    context = asyncio.run(ai_service.build_memory_context(user_id, "What happened on Lingling's birthday?", max_tokens=500))
    assert context.index("January 6") < context.index("Royal University")


def test_clear_hides_new_canonical_memories_summaries_and_embeddings(monkeypatch):
    import asyncio

    user_id = config.GIRLFRIEND_USER_ID
    old_timestamp = time.time() - 100
    old_text = "preclear important birthday memory amethyst"
    database.db_save_long_term_memory(
        user_id, "person:lingling", "date", "birthday", old_text,
        importance=1.0, confidence=1.0, created_at=old_timestamp,
    )
    database.db_save_progressive_summary(
        user_id,
        [{"id": 1, "date_str": "2026-09-01"}, {"id": 2, "date_str": "2026-09-02"}],
        "preclear progressive summary amethyst",
        created_at=old_timestamp,
    )
    database.db_save_embedding(user_id, old_text, [1.0, 0.0], created_at=old_timestamp)
    database.db_clear_user_history(user_id)
    monkeypatch.setattr(ai_service, "get_embedding", AsyncMock(return_value=[1.0, 0.0]))

    context = asyncio.run(ai_service.build_memory_context(user_id, "What was the birthday memory?"))
    assert old_text not in context
    assert "preclear progressive summary amethyst" not in context
    assert database.db_search_similar_messages(user_id, [1.0, 0.0], threshold=0.1) == []


def test_low_value_messages_do_not_become_long_term_memory():
    assert ai_service._should_extract_long_term_memory("hi") is False
    assert ai_service._should_extract_long_term_memory("okay lol") is False
    assert ai_service._should_extract_long_term_memory("remember this: my favorite color is black") is True


def test_embedding_search_reads_database_even_when_process_cache_is_partial():
    user_id = config.OWNER_USER_ID
    database.db_save_embedding(user_id, "old persistent message", [1.0, 0.0], created_at=time.time() - 100)
    database.db_save_embedding(user_id, "new cached message", [0.0, 1.0], created_at=time.time())
    database._in_memory_embeddings[user_id] = [{
        "user_id": user_id,
        "message_id": None,
        "text": "new cached message",
        "vector": [0.0, 1.0],
        "created_at": time.time(),
    }]

    embeddings = database.db_get_embeddings_for_user(user_id)
    assert {item["text"] for item in embeddings} == {"old persistent message", "new cached message"}


def test_progressive_summary_consolidates_old_chunk_but_keeps_recent_window(monkeypatch):
    import asyncio

    user_id = config.OWNER_USER_ID
    base = time.time() - 600
    for index in range(56):
        database.db_save_message(
            user_id,
            "user" if index % 2 == 0 else "model",
            f"Conversation detail number {index} about university and birthday plans",
            created_at=base + index,
        )
    monkeypatch.setattr(
        ai_service,
        "generate_gemini_response",
        AsyncMock(return_value="SUMMARY: They discussed university and birthday plans.\nTOPICS: university, birthday"),
    )
    monkeypatch.setattr(ai_service, "embed_and_save_message_async", AsyncMock())

    saved = asyncio.run(ai_service.consolidate_older_conversation(user_id, source_created_at=base + 1000))
    summaries = database.db_get_progressive_summaries(user_id)
    assert saved is True
    assert len(summaries) == 1
    assert summaries[0]["end_message_id"] < max(item.get("id", 0) for item in database.db_get_recent_messages_with_dates(user_id, limit=56))
    assert "birthday plans" in summaries[0]["summary"]


def test_memory_context_is_authorized_bounded_and_does_not_log_contents(monkeypatch, caplog):
    import asyncio

    unknown_user_id = 998812347
    assert asyncio.run(ai_service.build_memory_context(unknown_user_id, "private topic")) == ""

    user_id = config.OWNER_USER_ID
    secret_memory = "synthetic private memory marker garnet"
    database.db_save_long_term_memory(
        user_id, "user:5350669125", "general", "private_detail", secret_memory,
        importance=0.9, confidence=0.9,
    )
    monkeypatch.setattr(ai_service, "get_embedding", AsyncMock(return_value=[]))
    caplog.set_level("INFO")
    context = asyncio.run(ai_service.build_memory_context(user_id, "private memory question", max_tokens=200))
    assert secret_memory in context
    assert len(context) <= 800
    assert secret_memory not in caplog.text


# ──────────────────────────────────────────────
# Delivery, scheduling, and voice-memory behavior
# ──────────────────────────────────────────────
def test_split_for_telegram_respects_utf16_limit_and_keeps_content():
    import bot

    assert bot.split_for_telegram("short reply") == ["short reply"]

    paragraph = ("word " * 150).strip()
    text = "\n\n".join([paragraph] * 12)  # ~9,000 characters
    chunks = bot.split_for_telegram(text)
    assert len(chunks) >= 3
    assert all(bot._utf16_len(chunk) <= bot.TELEGRAM_TEXT_LIMIT for chunk in chunks)
    assert " ".join(chunks).split() == text.split()

    # Emoji count as two UTF-16 units for Telegram's limit.
    emoji_text = "💕" * 3000
    emoji_chunks = bot.split_for_telegram(emoji_text)
    assert all(bot._utf16_len(chunk) <= bot.TELEGRAM_TEXT_LIMIT for chunk in emoji_chunks)
    assert "".join(emoji_chunks) == emoji_text


def test_long_conversation_reply_is_split_into_multiple_messages(monkeypatch):
    import asyncio
    import bot

    monkeypatch.setattr(bot, "generate_companion_response", AsyncMock(return_value="lorem ipsum " * 900))
    monkeypatch.setattr(bot, "_schedule_memory_analysis", lambda *args, **kwargs: None)
    update = _mock_update(config.OWNER_USER_ID)
    update.effective_message.text = "explain everything"
    update.effective_message.message_id = 1

    asyncio.run(bot.handle_message(update, MagicMock()))

    sent = [call.args[0] for call in update.effective_message.reply_text.await_args_list]
    assert len(sent) >= 2
    assert all(bot._utf16_len(chunk) <= 4096 for chunk in sent)


def test_keep_chat_action_refreshes_until_block_finishes(monkeypatch):
    import asyncio
    import bot

    monkeypatch.setattr(bot, "_CHAT_ACTION_REFRESH_SECONDS", 0.01)
    chat = MagicMock()
    chat.send_action = AsyncMock()

    async def _test():
        async with bot.keep_chat_action(chat):
            await asyncio.sleep(0.06)
        calls_at_exit = chat.send_action.await_count
        await asyncio.sleep(0.03)
        return calls_at_exit

    calls_at_exit = asyncio.run(_test())
    assert calls_at_exit >= 3
    assert chat.send_action.await_count == calls_at_exit  # stopped refreshing


def test_keep_chat_action_ignores_send_action_errors():
    import asyncio
    import bot

    chat = MagicMock()
    chat.send_action = AsyncMock(side_effect=RuntimeError("telegram unavailable"))

    async def _test():
        async with bot.keep_chat_action(chat):
            return "done"

    assert asyncio.run(_test()) == "done"


def test_spawn_background_keeps_reference_until_task_finishes():
    import asyncio

    async def _test():
        release = asyncio.Event()

        async def _work():
            await release.wait()

        task = ai_service.spawn_background(_work())
        assert task in ai_service._background_tasks
        release.set()
        await task
        await asyncio.sleep(0)
        assert task not in ai_service._background_tasks

    asyncio.run(_test())


def test_companion_response_raise_on_failure_skips_fallback_text(monkeypatch):
    import asyncio

    monkeypatch.setattr(ai_service, "generate_gemini_response", AsyncMock(side_effect=RuntimeError("down")))
    fallback = asyncio.run(
        ai_service.generate_companion_response(
            chat_id=config.GIRLFRIEND_USER_ID,
            user_message="",
            user_id=config.GIRLFRIEND_USER_ID,
        )
    )
    assert "hiccup" in fallback

    with pytest.raises(RuntimeError):
        asyncio.run(
            ai_service.generate_companion_response(
                chat_id=config.GIRLFRIEND_USER_ID,
                user_message="",
                user_id=config.GIRLFRIEND_USER_ID,
                raise_on_failure=True,
            )
        )


def test_scheduled_message_is_skipped_and_owner_told_when_ai_keeps_failing(monkeypatch):
    import asyncio
    import bot

    monkeypatch.setattr(bot, "SCHEDULED_RETRY_DELAY_SECONDS", 0)
    failing = AsyncMock(side_effect=RuntimeError("AI down"))
    monkeypatch.setattr(bot, "generate_companion_response", failing)
    telegram_bot = MagicMock()
    telegram_bot.send_message = AsyncMock()

    asyncio.run(bot.send_good_morning(telegram_bot))

    assert failing.await_count == bot.SCHEDULED_GENERATION_ATTEMPTS
    assert all(call.kwargs["raise_on_failure"] for call in failing.await_args_list)
    recipients = [call.kwargs["chat_id"] for call in telegram_bot.send_message.await_args_list]
    assert recipients == [config.OWNER_USER_ID]
    assert "skipped" in telegram_bot.send_message.await_args.kwargs["text"]


def test_scheduled_message_retries_then_sends(monkeypatch):
    import asyncio
    import bot

    monkeypatch.setattr(bot, "SCHEDULED_RETRY_DELAY_SECONDS", 0)
    flaky = AsyncMock(side_effect=[RuntimeError("blip"), "good night princess 🌙"])
    monkeypatch.setattr(bot, "generate_companion_response", flaky)
    telegram_bot = MagicMock()
    telegram_bot.send_message = AsyncMock()

    asyncio.run(bot.send_good_night(telegram_bot))

    telegram_bot.send_message.assert_awaited_once_with(
        chat_id=config.GIRLFRIEND_USER_ID, text="good night princess 🌙"
    )


def test_scheduled_greeting_is_not_saved_as_a_message_from_ling(monkeypatch):
    import asyncio
    import bot

    monkeypatch.setattr(ai_service, "generate_gemini_response", AsyncMock(return_value="morning sunshine ☀️"))
    telegram_bot = MagicMock()
    telegram_bot.send_message = AsyncMock()

    asyncio.run(bot.send_good_morning(telegram_bot))

    stored = database.db_load_recent_history(config.GIRLFRIEND_USER_ID, limit=10)
    assert [turn["role"] for turn in stored] == ["model"]
    telegram_bot.send_message.assert_awaited_once()


def test_parse_voice_reply_formats():
    import bot

    assert bot.parse_voice_reply("REPLY: aww same 💕\nTRANSCRIPT: I miss you") == ("aww same 💕", "I miss you")
    assert bot.parse_voice_reply("**TRANSCRIPT:** ខ្ញុំនឿយហត់\n**REPLY:** rest a bit ok?") == (
        "rest a bit ok?",
        "ខ្ញុំនឿយហត់",
    )
    assert bot.parse_voice_reply("just a normal reply") == ("just a normal reply", None)
    assert bot.parse_voice_reply("TRANSCRIPT: cut off before the reply") == ("", "cut off before the reply")
    assert bot.parse_voice_reply("REPLY: hi\nTRANSCRIPT:   ") == ("hi", None)
    assert bot.parse_voice_reply(None) == ("", None)


def test_voice_message_transcript_is_remembered_without_duplicating_history(monkeypatch):
    import asyncio
    import bot

    monkeypatch.setattr(
        bot,
        "generate_gemini_response",
        AsyncMock(return_value="REPLY: you got this!! 💕\nTRANSCRIPT: my exam is tomorrow and I'm nervous"),
    )
    analyses = []
    monkeypatch.setattr(bot, "_schedule_memory_analysis", lambda *args: analyses.append(args))
    monkeypatch.setattr(bot, "spawn_background", lambda coro: coro.close())

    update = _mock_update(config.GIRLFRIEND_USER_ID)
    update.effective_message.message_id = 42
    update.effective_message.voice = SimpleNamespace(file_id="voice-1", mime_type="audio/ogg", duration=4)
    tg_file = MagicMock()
    tg_file.download_as_bytearray = AsyncMock(return_value=bytearray(b"OggS"))
    context = MagicMock()
    context.bot.get_file = AsyncMock(return_value=tg_file)

    asyncio.run(bot.handle_voice(update, context))

    update.effective_message.reply_text.assert_awaited_once_with("you got this!! 💕")
    note = "[voice message] my exam is tomorrow and I'm nervous"
    stored = database.db_load_recent_history(config.GIRLFRIEND_USER_ID, limit=10)
    assert [turn["text"] for turn in stored] == [note, "you got this!! 💕"]
    # The in-memory history started cold; the new turn must appear exactly once.
    cached = ai_service.chat_histories[config.GIRLFRIEND_USER_ID]
    assert [turn["text"] for turn in cached] == [note, "you got this!! 💕"]
    assert analyses and analyses[0][4] == "my exam is tomorrow and I'm nervous"


# ──────────────────────────────────────────────
# Hung Gemini requests and concurrent chats
# ──────────────────────────────────────────────
def _fake_gemini_response(text):
    part = SimpleNamespace(text=text, thought=False)
    return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])


def _fake_gemini_client(generate_content):
    return SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))


def test_stalled_gemini_model_times_out_and_fails_over(monkeypatch):
    import asyncio

    calls = []

    async def _generate_content(*, model, contents, config):
        calls.append(model)
        if model == config_models[0]:
            await asyncio.sleep(3600)  # a request that never comes back
        return _fake_gemini_response(f"reply from {model}")

    config_models = ai_service.GEMINI_MODELS
    monkeypatch.setattr(ai_service, "gemini_client", _fake_gemini_client(_generate_content))
    monkeypatch.setattr(ai_service, "GEMINI_REQUEST_TIMEOUT_SECONDS", 0.05)

    started = time.monotonic()
    reply = asyncio.run(ai_service.generate_gemini_response("hi"))

    assert reply == f"reply from {config_models[1]}"
    assert calls[:2] == [config_models[0], config_models[1]]  # no thinking=False retry on a stalled model
    assert time.monotonic() - started < 2


def test_gemini_total_deadline_stops_a_reply_that_would_hang_forever(monkeypatch):
    import asyncio

    async def _always_hangs(**kwargs):
        await asyncio.sleep(3600)

    monkeypatch.setattr(ai_service, "gemini_client", _fake_gemini_client(_always_hangs))
    monkeypatch.setattr(ai_service, "GEMINI_REQUEST_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(ai_service, "GEMINI_TOTAL_TIMEOUT_SECONDS", 0.12)

    started = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out"):
        asyncio.run(ai_service.generate_gemini_response("hi"))
    assert time.monotonic() - started < 2

    # A user-facing reply falls back to a friendly message instead of never answering.
    reply = asyncio.run(
        ai_service.generate_companion_response(
            chat_id=config.OWNER_USER_ID, user_message="hi", user_id=config.OWNER_USER_ID
        )
    )
    assert "Yuke" in reply


def test_slow_reply_for_one_person_does_not_block_the_other(monkeypatch):
    import asyncio
    import bot

    async def _test():
        release_ling = asyncio.Event()

        async def _generate(**kwargs):
            if kwargs["user_id"] == config.GIRLFRIEND_USER_ID:
                await release_ling.wait()
                return "reply for ling"
            return "reply for yuke"

        monkeypatch.setattr(bot, "generate_companion_response", _generate)
        monkeypatch.setattr(bot, "_schedule_memory_analysis", lambda *args, **kwargs: None)
        monkeypatch.setattr(bot, "is_query_about_ling", lambda _text: False)

        ling_update = _mock_update(config.GIRLFRIEND_USER_ID)
        ling_update.effective_message.text = "hello there"
        ling_update.effective_message.message_id = 1
        yuke_update = _mock_update(config.OWNER_USER_ID)
        yuke_update.effective_message.text = "hi"
        yuke_update.effective_message.message_id = 2

        ling_task = asyncio.create_task(bot.handle_message(ling_update, MagicMock()))
        await asyncio.sleep(0.01)
        await asyncio.wait_for(bot.handle_message(yuke_update, MagicMock()), timeout=1)
        yuke_update.effective_message.reply_text.assert_awaited_once_with("reply for yuke")
        assert not ling_task.done()

        release_ling.set()
        await asyncio.wait_for(ling_task, timeout=1)
        ling_update.effective_message.reply_text.assert_awaited_once_with("reply for ling")

    asyncio.run(_test())


def test_same_person_messages_are_still_handled_in_order(monkeypatch):
    import asyncio
    import bot

    async def _test():
        order = []
        release_first = asyncio.Event()

        async def _generate(**kwargs):
            text = kwargs["user_message"]
            order.append(f"start {text}")
            if text == "first message":
                await release_first.wait()
            order.append(f"end {text}")
            return f"re: {text}"

        monkeypatch.setattr(bot, "generate_companion_response", _generate)
        monkeypatch.setattr(bot, "_schedule_memory_analysis", lambda *args, **kwargs: None)
        monkeypatch.setattr(bot, "is_query_about_ling", lambda _text: False)

        updates = []
        for message_id, text in ((1, "first message"), (2, "second message")):
            update = _mock_update(config.OWNER_USER_ID)
            update.effective_message.text = text
            update.effective_message.message_id = message_id
            updates.append(update)

        first = asyncio.create_task(bot.handle_message(updates[0], MagicMock()))
        await asyncio.sleep(0.01)
        second = asyncio.create_task(bot.handle_message(updates[1], MagicMock()))
        await asyncio.sleep(0.01)
        assert order == ["start first message"]  # second waits for the first

        release_first.set()
        await asyncio.wait_for(asyncio.gather(first, second), timeout=1)
        assert order == ["start first message", "end first message", "start second message", "end second message"]

    asyncio.run(_test())


# ──────────────────────────────────────────────
# Per-model circuit breaker (reply speed)
# ──────────────────────────────────────────────
def test_unhealthy_model_is_benched_and_skipped_on_next_call(monkeypatch):
    import asyncio

    primary = ai_service.GEMINI_MODELS[0]
    healthy = ai_service.GEMINI_MODELS[1]
    calls = []

    async def _generate(*, model, contents, config):
        calls.append(model)
        if model == primary:
            raise RuntimeError("503 UNAVAILABLE. the model is overloaded")
        return _fake_gemini_response(f"ok from {model}")

    monkeypatch.setattr(ai_service, "gemini_client", _fake_gemini_client(_generate))

    # First reply: tries the (dead) primary, benches it, falls over to the healthy model.
    first = asyncio.run(ai_service.generate_gemini_response("hi"))
    assert first == f"ok from {healthy}"
    assert calls[0] == primary
    assert primary in ai_service._model_unhealthy_until

    # Second reply: the benched primary is skipped, so the healthy model answers first.
    calls.clear()
    second = asyncio.run(ai_service.generate_gemini_response("hi again"))
    assert second == f"ok from {healthy}"
    assert calls[0] == healthy
    assert primary not in calls


def test_benched_model_is_retried_after_cooldown_and_restored_on_success(monkeypatch):
    import asyncio

    primary = ai_service.GEMINI_MODELS[0]

    async def _generate(*, model, contents, config):
        return _fake_gemini_response(f"ok from {model}")

    monkeypatch.setattr(ai_service, "gemini_client", _fake_gemini_client(_generate))
    # Pretend the primary was benched, but the cooldown has already expired.
    ai_service._model_unhealthy_until[primary] = time.monotonic() - 1

    reply = asyncio.run(ai_service.generate_gemini_response("hi"))
    assert reply == f"ok from {primary}"  # cooldown passed, primary tried and works
    assert primary not in ai_service._model_unhealthy_until  # success clears the bench


def test_ordering_keeps_all_models_even_when_every_model_is_benched(monkeypatch):
    now = time.monotonic()
    for m in ai_service.GEMINI_MODELS:
        ai_service._model_unhealthy_until[m] = now + 999
    ordered = ai_service._ordered_models_by_health()
    assert set(ordered) == set(ai_service.GEMINI_MODELS)
    assert len(ordered) == len(ai_service.GEMINI_MODELS)


# ──────────────────────────────────────────────
# Ling care: period window & proactive check-ins
# ──────────────────────────────────────────────
def _pp_ts(year, month, day, hour, minute=0):
    return config.TIMEZONE.localize(datetime(year, month, day, hour, minute)).timestamp()


def _setup_checkin(monkeypatch, messages):
    import bot

    monkeypatch.setattr(bot, "_checkin_state", {"next_at": None, "sent_at": []})
    monkeypatch.setattr(bot, "_random_checkin_gap_seconds", lambda: 90 * 60)
    monkeypatch.setattr(bot, "db_get_recent_messages_with_dates", lambda uid, limit=20: list(messages))
    monkeypatch.setattr(bot, "db_get_cleared_at", lambda uid: 0.0)
    generate = AsyncMock(return_value="hey ling, what did you eat today? 🍜")
    monkeypatch.setattr(bot, "generate_companion_response", generate)
    telegram_bot = MagicMock()
    telegram_bot.send_message = AsyncMock()
    return bot, generate, telegram_bot


def test_ling_period_window_is_20th_to_25th():
    assert not config.is_ling_period_window(19)
    assert all(config.is_ling_period_window(d) for d in range(20, 26))
    assert not config.is_ling_period_window(26)


def test_checkin_directive_adds_period_care_only_in_window():
    import bot

    in_window = bot._checkin_directive(datetime.fromtimestamp(_pp_ts(2026, 12, 22, 14), config.TIMEZONE))
    outside = bot._checkin_directive(datetime.fromtimestamp(_pp_ts(2026, 12, 10, 14), config.TIMEZONE))
    assert config.LING_PERIOD_CARE_HINT in in_window
    assert config.LING_PERIOD_CARE_HINT not in outside
    assert "ONE curious question" in outside


def test_checkin_not_sent_outside_waking_hours(monkeypatch):
    import asyncio

    bot, generate, telegram_bot = _setup_checkin(monkeypatch, [])
    assert asyncio.run(bot.maybe_send_ling_checkin(telegram_bot, now=_pp_ts(2026, 12, 10, 23, 30))) is False
    assert asyncio.run(bot.maybe_send_ling_checkin(telegram_bot, now=_pp_ts(2026, 12, 10, 8, 30))) is False
    generate.assert_not_awaited()


def test_checkin_sent_when_due_then_paced(monkeypatch):
    import asyncio

    now = _pp_ts(2026, 12, 10, 15)
    msgs = [{"role": "user", "text": "hi", "created_at": now - 3 * 3600}]
    bot, generate, telegram_bot = _setup_checkin(monkeypatch, msgs)

    assert asyncio.run(bot.maybe_send_ling_checkin(telegram_bot, now=now)) is True
    assert telegram_bot.send_message.await_args.kwargs["chat_id"] == config.GIRLFRIEND_USER_ID
    # A few minutes later it is not due again yet.
    assert asyncio.run(bot.maybe_send_ling_checkin(telegram_bot, now=now + 10 * 60)) is False
    assert generate.await_count == 1


def test_checkin_skipped_when_ling_chatted_recently(monkeypatch):
    import asyncio

    now = _pp_ts(2026, 12, 10, 15)
    msgs = [{"role": "user", "text": "hi", "created_at": now - 20 * 60}]
    bot, generate, telegram_bot = _setup_checkin(monkeypatch, msgs)
    assert asyncio.run(bot.maybe_send_ling_checkin(telegram_bot, now=now)) is False
    generate.assert_not_awaited()


def test_checkin_goes_quiet_after_two_unanswered(monkeypatch):
    import asyncio

    start = _pp_ts(2026, 12, 10, 10)
    msgs = [{"role": "user", "text": "hi", "created_at": start - 3 * 3600}]
    bot, generate, telegram_bot = _setup_checkin(monkeypatch, msgs)

    assert asyncio.run(bot.maybe_send_ling_checkin(telegram_bot, now=start)) is True
    assert asyncio.run(bot.maybe_send_ling_checkin(telegram_bot, now=start + 2 * 3600)) is True
    # Two ignored check-ins: stays quiet even when the next one would be due.
    assert asyncio.run(bot.maybe_send_ling_checkin(telegram_bot, now=start + 4 * 3600)) is False
    assert generate.await_count == 2

    # She replies (long enough ago not to count as "just chatting") -> check-ins resume.
    msgs.append({"role": "user", "text": "sorry was busy", "created_at": start + 4 * 3600 + 60})
    later = start + 4 * 3600 + 2 * 3600
    assert asyncio.run(bot.maybe_send_ling_checkin(telegram_bot, now=later)) is True


def test_migrate_legacy_memories_copies_once(monkeypatch):
    uid = 77880011
    monkeypatch.setattr(ai_service, "AUTHORIZED_USER_IDS", frozenset({uid}))
    database.db_save_fact(uid, "Loves Khmer noodles")
    database.db_save_memory_item(uid, "plan", "Visit grandma on Sunday", "going to grandma sunday", "2026-11-29")
    database.db_save_user_profile(uid, {"favorite_things": ["iced latte"], "ongoing_topics": [], "recurring_concerns": []})

    first = ai_service.migrate_legacy_memories()
    second = ai_service.migrate_legacy_memories()

    ltm = database.db_get_long_term_memories(uid)
    contents = {m["content"]: m for m in ltm}
    assert first == 3 and second == 0
    assert "Loves Khmer noodles" in contents
    assert contents["Visit grandma on Sunday"]["category"] == "plan"
    assert contents["Favorite: iced latte"]["category"] == "favorite"
    assert all(m["mention_count"] == 1 for m in ltm)


def test_ling_small_details_are_remembered_but_not_for_others():
    import asyncio

    record = {"entity": "self", "category": "general", "content": "Had iced coffee after class", "importance": 0.35}
    saved_ling = asyncio.run(ai_service._save_structured_memory_records(
        config.GIRLFRIEND_USER_ID, [record], "had iced coffee after class today"))
    saved_other = asyncio.run(ai_service._save_structured_memory_records(
        99112233, [record], "had iced coffee after class today"))
    assert saved_ling == 1
    assert saved_other == 0
    assert any("iced coffee" in m["content"] for m in database.db_get_long_term_memories(config.GIRLFRIEND_USER_ID))


def test_holistic_keeps_plain_facts_alongside_structured_memories():
    import asyncio
    from unittest.mock import patch

    uid = 55667788
    json_response = """{
        "emotional_state": {"score": 4, "label": "happy"},
        "distress": {"is_distressed": false, "summary": null},
        "facts": ["Her best friend is called Srey Pich"],
        "memories": [],
        "profile_updates": {},
        "long_term_memories": [
            {"entity": "self", "category": "preference", "key": "favorite_drink",
             "content": "Favorite drink is iced matcha", "importance": 0.7, "confidence": 0.8}
        ]
    }"""
    with patch("ai_service.generate_gemini_response", AsyncMock(return_value=json_response)):
        asyncio.run(ai_service.analyze_ling_message_holistically(
            ling_message="my bff srey pich and i got iced matcha", user_id=uid, bot=MagicMock()))
    contents = [m["content"] for m in database.db_get_long_term_memories(uid)]
    assert "Favorite drink is iced matcha" in contents
    assert "Her best friend is called Srey Pich" in contents


def test_failing_model_is_benched_longer_each_time_and_reset_on_success():
    model = "gemini-test-model"
    start = time.monotonic()
    ai_service._bench_model(model, "server_error")
    first = ai_service._model_unhealthy_until[model] - start
    ai_service._bench_model(model, "server_error")
    second = ai_service._model_unhealthy_until[model] - start
    for _ in range(10):
        ai_service._bench_model(model, "server_error")
    capped = ai_service._model_unhealthy_until[model] - time.monotonic()
    assert 290 <= first <= 310
    assert 890 <= second <= 910
    assert capped <= ai_service.MODEL_MAX_COOLDOWN_SECONDS + 1
    ai_service._model_failure_streak.pop(model, None)
    ai_service._model_unhealthy_until.pop(model, None)


@pytest.mark.parametrize("text", [
    "did you message him yet",
    "i will tell him about my exam tomorrow",
    "my friend said dont text him back lol",
])
def test_ling_relay_does_not_trigger_on_ordinary_sentences(text):
    assert not any(re.search(p, text, re.IGNORECASE) for p in config.RELAY_TO_YUKE_PATTERNS)


@pytest.mark.parametrize("text,expected", [
    ("tell him i miss him", "i miss him"),
    ("can you text yuke: call me later", "call me later"),
    ('pls message lyhour "good luck today"', "good luck today"),
])
def test_ling_relay_still_matches_real_requests(text, expected):
    match = next(m for m in (re.search(p, text, re.IGNORECASE) for p in config.RELAY_TO_YUKE_PATTERNS) if m)
    assert match.group(1).strip().strip('"') == expected


def test_ling_relay_cancel_and_move_on_never_send(monkeypatch):
    import asyncio
    import bot

    monkeypatch.setattr(bot, "generate_companion_response", AsyncMock(return_value="hehe okay 💕"))
    monkeypatch.setattr(bot, "_schedule_memory_analysis", lambda *args, **kwargs: None)

    async def _test():
        update = _mock_update(config.GIRLFRIEND_USER_ID)
        context = MagicMock()
        context.user_data = {}
        context.bot.send_message = AsyncMock()

        update.effective_message.text = "tell him i'm home"
        await bot.handle_message(update, context)
        update.effective_message.text = "nah"
        await bot.handle_message(update, context)

        update.effective_message.text = "tell him i'm home"
        await bot.handle_message(update, context)
        update.effective_message.text = "what should i eat tonight"  # moved on
        await bot.handle_message(update, context)
        update.effective_message.text = "ok"  # must not send the stale relay
        await bot.handle_message(update, context)

        context.bot.send_message.assert_not_awaited()
        assert "pending_relay_to_yuke" not in context.user_data

    asyncio.run(_test())


def test_owner_stale_relay_is_dropped_when_he_moves_on(monkeypatch):
    import asyncio
    import bot

    monkeypatch.setattr(bot, "generate_companion_response", AsyncMock(return_value="sure bro"))
    monkeypatch.setattr(bot, "_schedule_memory_analysis", lambda *args, **kwargs: None)
    monkeypatch.setattr(bot, "is_query_about_ling", lambda text: False)

    async def _test():
        update = _mock_update(config.OWNER_USER_ID)
        context = MagicMock()
        context.user_data = {}
        context.bot.send_message = AsyncMock()
        update.effective_message.text = "tell ling good luck on the exam"
        await bot.handle_message(update, context)
        assert context.user_data.get("pending_relay")
        update.effective_message.text = "anyway what's 2+2"
        await bot.handle_message(update, context)
        assert "pending_relay" not in context.user_data

    asyncio.run(_test())


@pytest.mark.parametrize("text,expected", [
    ("how is ling doing", True),
    ("how's my gf", True),
    ("is she okay", True),
    ("give me an update on her", True),
    ("idk how she does it", False),
    ("how she laughed was so cute", False),
    ("she said the report on her desk is due", False),
])
def test_how_is_ling_only_matches_real_questions(text, expected):
    assert any(re.search(p, text) for p in config.HOW_IS_LING_PATTERNS) is expected


def test_clear_hides_pre_clear_records_from_all_retrievals():
    user_id = config.OWNER_USER_ID
    old_at = time.time() - 60
    old_date = config.get_cambodia_date(old_at)
    old_text = "preclear private sentinel violet"

    database.db_save_message(user_id, "user", old_text, date_str=old_date, created_at=old_at)
    database.db_save_fact(user_id, "preclear favorite", created_at=old_at)
    database.db_log_mood(user_id, 2, "stressed", created_at=old_at)
    database.db_save_memory_item(
        user_id, "detail", old_text, old_text, date_str=old_date, created_at=old_at
    )
    database.db_save_or_update_summary(user_id, old_date, old_text, created_at=old_at)
    database.db_save_user_profile(user_id, {"favorite_things": [old_text]}, updated_at=old_at)
    database.db_save_embedding(user_id, old_text, [1.0, 0.0], created_at=old_at)

    assert database.db_load_recent_history(user_id)
    assert database.db_search_messages_by_keyword(user_id, "violet")
    assert database.db_search_messages_by_date(user_id, old_date)
    assert database.db_search_similar_messages(user_id, [1.0, 0.0], threshold=0.9)
    assert database.db_get_memories_for_user(user_id)
    assert database.db_get_recent_summaries(user_id)

    ai_service.chat_histories[user_id] = [{"role": "user", "text": old_text}]
    database.db_clear_user_history(user_id)
    ai_service.invalidate_chat_history(user_id)
    cleared_at = database.db_get_cleared_at(user_id)

    assert database.db_load_recent_history(user_id) == []
    assert database.db_get_recent_messages_with_dates(user_id) == []
    assert database.db_search_messages_by_keyword(user_id, "violet") == []
    assert database.db_search_messages_by_date(user_id, old_date) == []
    assert database.db_search_similar_messages(user_id, [1.0, 0.0], threshold=0.9) == []
    assert database.db_get_facts(user_id) == []
    assert database.db_get_mood_summary(user_id, days=3650) == []
    assert database.db_get_memories_for_user(user_id) == []
    assert database.db_get_recent_summaries(user_id) == []
    assert database.db_get_user_profile(user_id)["favorite_things"] == []

    new_at = cleared_at + 1
    database.db_save_message(user_id, "user", "new after clear", date_str=old_date, created_at=new_at)
    database.db_save_fact(user_id, "new favorite", created_at=new_at)
    database.db_log_mood(user_id, 4, "happy", created_at=new_at)
    database.db_save_memory_item(
        user_id, "detail", "new detail", "new after clear", date_str=old_date, created_at=new_at
    )
    database.db_save_or_update_summary(user_id, old_date, "new summary", created_at=new_at)
    database.db_save_user_profile(user_id, {"favorite_things": ["new favorite"]}, updated_at=new_at)
    database.db_save_embedding(user_id, "new semantic text", [1.0, 0.0], created_at=new_at)

    assert [m["text"] for m in database.db_load_recent_history(user_id)] == ["new after clear"]
    assert [m["text"] for m in database.db_search_messages_by_keyword(user_id, "new after")] == ["new after clear"]
    assert [m["text"] for m in database.db_search_messages_by_date(user_id, old_date)] == ["new after clear"]
    assert database.db_get_facts(user_id) == ["new favorite"]
    assert [m["label"] for m in database.db_get_mood_summary(user_id, days=3650)] == ["happy"]
    assert [m["content"] for m in database.db_get_memories_for_user(user_id)] == ["new detail"]
    assert [m["summary"] for m in database.db_get_recent_summaries(user_id)] == ["new summary"]
    assert database.db_get_user_profile(user_id)["favorite_things"] == ["new favorite"]
    similar = database.db_search_similar_messages(user_id, [1.0, 0.0], threshold=0.9)
    assert [m["text"] for m in similar] == ["new semantic text"]


def test_clear_prevents_old_history_from_report_and_ai_context():
    import asyncio
    from unittest.mock import patch

    user_id = config.GIRLFRIEND_USER_ID
    old_at = time.time() - 60
    secret_text = "old private report sentinel amethyst"
    database.db_save_message(user_id, "user", secret_text, created_at=old_at)
    ai_service.chat_histories[user_id] = [{"role": "user", "text": secret_text}]

    async def _test():
        database.db_clear_user_history(user_id)
        ai_service.invalidate_chat_history(user_id)

        answer = await ai_service.answer_yuke_query_about_ling(
            "what did ling say about amethyst?", config.OWNER_USER_ID
        )
        assert secret_text not in answer

        mock_generate = AsyncMock(return_value="fresh answer")
        with patch("ai_service.generate_gemini_response", mock_generate):
            await ai_service.generate_companion_response(
                chat_id=user_id,
                user_id=user_id,
                user_message="fresh question",
            )
        assert secret_text not in repr(mock_generate.call_args.args[0])

    asyncio.run(_test())


def test_relay_to_blocked_ling_explains_and_saves_nothing(monkeypatch):
    import asyncio
    import bot
    from telegram.error import Forbidden

    monkeypatch.setattr(bot, "_ling_unreachable", {"since": None, "last_failed_at": 0.0, "notified_at": 0.0})
    monkeypatch.setattr(bot, "generate_companion_response", AsyncMock(return_value="Yuke says hi 💕"))
    monkeypatch.setattr(bot, "_schedule_memory_analysis", lambda *args, **kwargs: None)

    async def _test():
        update = _mock_update(config.OWNER_USER_ID)
        context = MagicMock()
        context.user_data = {}
        context.bot.send_message = AsyncMock(side_effect=Forbidden("Forbidden: bot was blocked by the user"))
        update.effective_message.text = "text her jo"
        await bot.handle_message(update, context)
        update.effective_message.text = "yes"
        await bot.handle_message(update, context)
        return update

    before = len(database.db_get_recent_messages_with_dates(config.GIRLFRIEND_USER_ID, 50))
    update = asyncio.run(_test())
    replies = [c.args[0] for c in update.effective_message.reply_text.await_args_list]
    assert replies[-1] == bot.LING_UNREACHABLE_MESSAGE
    assert len(database.db_get_recent_messages_with_dates(config.GIRLFRIEND_USER_ID, 50)) == before
    assert bot.ling_is_unreachable()


def test_scheduled_message_to_blocked_ling_notifies_yuke_once_and_pauses_checkins(monkeypatch):
    import asyncio
    import bot
    from telegram.error import Forbidden

    monkeypatch.setattr(bot, "_ling_unreachable", {"since": None, "last_failed_at": 0.0, "notified_at": 0.0})
    telegram_bot = MagicMock()

    async def fake_send(chat_id, text, **kwargs):
        if chat_id == config.GIRLFRIEND_USER_ID:
            raise Forbidden("Forbidden: bot was blocked by the user")

    telegram_bot.send_message = AsyncMock(side_effect=fake_send)
    assert asyncio.run(bot._send_scheduled_to_ling(telegram_bot, "good morning!")) is False
    assert asyncio.run(bot._send_scheduled_to_ling(telegram_bot, "noon hug")) is False
    owner_notices = [c for c in telegram_bot.send_message.await_args_list if c.kwargs["chat_id"] == config.OWNER_USER_ID]
    assert len(owner_notices) == 1

    # While unreachable (and she hasn't written since), check-ins are skipped without an AI call.
    now = _pp_ts(2026, 12, 10, 15)
    bot_mod, generate, tb = _setup_checkin(monkeypatch, [{"role": "user", "text": "hi", "created_at": now - 5 * 3600}])
    bot._ling_unreachable["since"] = now - 3600
    bot._ling_unreachable["last_failed_at"] = now - 3600
    assert asyncio.run(bot.maybe_send_ling_checkin(tb, now=now)) is False
    generate.assert_not_awaited()

    # Once she messages the bot again, check-ins resume.
    bot._checkin_state["next_at"] = None
    msgs = [{"role": "user", "text": "i'm back", "created_at": now - 2 * 3600 + 1800}]
    monkeypatch.setattr(bot, "db_get_recent_messages_with_dates", lambda uid, limit=20: msgs)
    bot._ling_unreachable["since"] = now - 2 * 3600
    assert asyncio.run(bot.maybe_send_ling_checkin(tb, now=now)) is True
    assert not bot.ling_is_unreachable()


def test_scheduled_generation_skipped_while_ling_unreachable_then_retried(monkeypatch):
    import asyncio
    import bot

    now = time.time()
    monkeypatch.setattr(bot, "_ling_unreachable", {"since": now - 60, "last_failed_at": now - 60, "notified_at": now})
    generate = AsyncMock(return_value="good morning ☀️")
    monkeypatch.setattr(bot, "generate_companion_response", generate)
    out = asyncio.run(bot._generate_scheduled_message(MagicMock(), "good morning", chat_id=config.GIRLFRIEND_USER_ID))
    assert out is None
    generate.assert_not_awaited()

    # After the retry window it tries again.
    bot._ling_unreachable["last_failed_at"] = now - bot.LING_UNREACHABLE_NOTICE_SECONDS - 1
    out = asyncio.run(bot._generate_scheduled_message(MagicMock(), "good morning", chat_id=config.GIRLFRIEND_USER_ID))
    assert out == "good morning ☀️"


@pytest.mark.parametrize("text", [
    "should I call her today",
    "I'm meeting her today",
    "what did I buy for her birthday",
    "what happened at the party with her",
])
def test_ordinary_sentences_are_not_treated_as_ling_queries(text):
    assert ai_service.is_query_about_ling(text) is False


def test_relay_never_delivers_the_ai_failure_fallback_to_ling(monkeypatch):
    import asyncio
    import bot

    async def _test():
        update = _mock_update(config.OWNER_USER_ID)
        update.effective_message.text = "yes"
        context = MagicMock()
        context.user_data = {"pending_relay": "miss you"}
        context.bot.send_message = AsyncMock()
        generated = AsyncMock(side_effect=RuntimeError("gemini down"))
        monkeypatch.setattr(bot, "generate_companion_response", generated)

        await bot.handle_message(update, context)

        assert generated.await_args.kwargs["raise_on_failure"] is True
        context.bot.send_message.assert_not_awaited()
        replies = [c.args[0] for c in update.effective_message.reply_text.await_args_list]
        assert not any("sent!" in r for r in replies)
        assert database.db_load_recent_history(config.GIRLFRIEND_USER_ID) == []

    asyncio.run(_test())


def test_pdf_topic_failure_does_not_make_a_pdf_of_the_error(monkeypatch):
    import asyncio
    import bot

    async def _test():
        update = _mock_update(config.GIRLFRIEND_USER_ID)
        update.effective_message.text = "make a pdf about integrals"
        context = MagicMock()
        context.user_data = {}
        generated = AsyncMock(side_effect=RuntimeError("gemini down"))
        make_pdf = AsyncMock()
        monkeypatch.setattr(bot, "generate_companion_response", generated)
        monkeypatch.setattr(bot, "create_and_send_pdf", make_pdf)

        await bot.handle_message(update, context)

        kwargs = generated.await_args.kwargs
        assert kwargs["raise_on_failure"] is True and kwargs["save_to_history"] is False
        make_pdf.assert_not_awaited()

    asyncio.run(_test())


def test_ling_prompt_is_honest_about_being_an_ai_and_not_secret():
    prompt = config.SYSTEM_PROMPT_LINGLING
    assert "honestly" in prompt
    assert "Never promise that what she tells you stays secret" in prompt


# ──────────────────────────────────────────────
# Medium review fixes
# ──────────────────────────────────────────────
def test_reply_filter_keeps_princess_in_yukes_drafts():
    reply = 'Try this: "Hey princess, I miss you 💕"'
    assert ai_service.validate_and_sanitize_response(reply, "yuke") == reply


@pytest.mark.parametrize("reply, expected", [
    ("what's up bro! how was class", "what's up girl! how was class"),
    ("lol bro that quiz was hard", "lol girl that quiz was hard"),
    ("ok bro, go sleep", "ok girl, go sleep"),
    ("the word 'bro' is just slang", "the word 'bro' is just slang"),
    ('tell him "thanks bro" lol', 'tell him "thanks bro" lol'),
    ("my brother is a bro-fist expert", "my brother is a bro-fist expert"),
])
def test_reply_filter_only_replaces_bro_used_to_address_ling(reply, expected):
    assert ai_service.validate_and_sanitize_response(reply, "lingling") == expected


def test_ling_prompt_has_crisis_rule():
    prompt = config.SYSTEM_PROMPT_LINGLING
    assert "IF SHE MIGHT BE IN DANGER" in prompt
    assert "emergency services" in prompt


def test_failed_distress_alert_does_not_start_the_cooldown(monkeypatch):
    import asyncio

    monkeypatch.setattr(ai_service, "last_distress_alert_time", 0.0)
    tg = MagicMock()
    tg.send_message = AsyncMock(side_effect=[RuntimeError("network"), None])

    assert asyncio.run(ai_service.send_distress_alert(tg)) is False
    assert ai_service.last_distress_alert_time == 0.0
    assert asyncio.run(ai_service.send_distress_alert(tg)) is True
    assert ai_service.last_distress_alert_time > 0


def test_crisis_alert_ignores_cooldown_and_is_urgent(monkeypatch):
    import asyncio

    monkeypatch.setattr(ai_service, "last_distress_alert_time", time.time())
    tg = MagicMock()
    tg.send_message = AsyncMock()

    assert asyncio.run(ai_service.send_distress_alert(tg)) is False  # ordinary: cooled down
    assert asyncio.run(ai_service.send_distress_alert(tg, crisis=True)) is True
    assert tg.send_message.await_args.kwargs["text"] == ai_service.CRISIS_ALERT_MESSAGE


def test_fallback_detector_sends_crisis_alert(monkeypatch):
    import asyncio

    monkeypatch.setattr(ai_service, "last_distress_alert_time", time.time())
    monkeypatch.setattr(
        ai_service, "generate_gemini_response",
        AsyncMock(return_value="DISTRESSED: YES\nCRISIS: YES\nSUMMARY: she may be unsafe"),
    )
    tg = MagicMock()
    tg.send_message = AsyncMock()
    asyncio.run(ai_service.detect_and_report_ling_distress(tg, "synthetic worrying message text"))
    assert tg.send_message.await_args.kwargs["text"] == ai_service.CRISIS_ALERT_MESSAGE


def test_holistic_analysis_sends_crisis_alert(monkeypatch):
    import asyncio
    import json as _json

    monkeypatch.setattr(ai_service, "last_distress_alert_time", time.time())
    payload = {
        "emotional_state": {"score": 1, "label": "very_sad", "implicit_tone": "hopeless"},
        "distress": {"is_distressed": True, "is_crisis": True, "summary": "may be unsafe"},
        "facts": [], "memories": [], "long_term_memories": [],
        "profile_updates": {"favorite_things": [], "ongoing_topics": [], "recurring_concerns": []},
    }
    monkeypatch.setattr(ai_service, "generate_gemini_response", AsyncMock(return_value=_json.dumps(payload)))
    tg = MagicMock()
    tg.send_message = AsyncMock()
    asyncio.run(ai_service.analyze_ling_message_holistically(
        "synthetic worrying message text", config.GIRLFRIEND_USER_ID, tg,
    ))
    assert tg.send_message.await_args.kwargs["text"] == ai_service.CRISIS_ALERT_MESSAGE


class _FakeHTTPResponse:
    def __init__(self, data):
        self._data = data

    def read(self, n=-1):
        return self._data if n < 0 else self._data[:n]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_font_download_rejects_non_font_and_leaves_nothing(monkeypatch, tmp_path):
    import asyncio

    font = tmp_path / "fonts" / "DejaVuSans.ttf"
    monkeypatch.setattr(ai_service, "FONT_DIR", str(font.parent))
    monkeypatch.setattr(ai_service, "FONT_FILE", str(font))
    monkeypatch.setattr(
        ai_service.urllib.request, "urlopen",
        lambda url, timeout: _FakeHTTPResponse(b"<html>rate limited</html>" * 10_000),
    )
    assert asyncio.run(ai_service.ensure_font()) is False
    assert list(font.parent.iterdir()) == []


def test_font_download_saves_a_valid_font(monkeypatch, tmp_path):
    import asyncio

    font = tmp_path / "fonts" / "DejaVuSans.ttf"
    seen = {}
    monkeypatch.setattr(ai_service, "FONT_DIR", str(font.parent))
    monkeypatch.setattr(ai_service, "FONT_FILE", str(font))

    def fake_urlopen(url, timeout):
        seen["timeout"] = timeout
        return _FakeHTTPResponse(b"\x00\x01\x00\x00" + b"\x00" * 200_000)

    monkeypatch.setattr(ai_service.urllib.request, "urlopen", fake_urlopen)
    assert asyncio.run(ai_service.ensure_font()) is True
    assert font.read_bytes()[:4] == b"\x00\x01\x00\x00"
    assert seen["timeout"] == ai_service.FONT_DOWNLOAD_TIMEOUT_SECONDS
    assert [p.name for p in font.parent.iterdir()] == ["DejaVuSans.ttf"]


def test_unanswered_checkin_limit_survives_a_restart(monkeypatch):
    import asyncio

    start = _pp_ts(2026, 12, 10, 10)
    msgs = [{"role": "user", "text": "hi", "created_at": start - 3 * 3600}]
    bot, generate, telegram_bot = _setup_checkin(monkeypatch, msgs)
    bot._checkin_state["sent_at"] = None  # as after a fresh start

    assert asyncio.run(bot.maybe_send_ling_checkin(telegram_bot, now=start)) is True
    assert asyncio.run(bot.maybe_send_ling_checkin(telegram_bot, now=start + 2 * 3600)) is True

    # Simulate a restart: in-memory state is gone, the database still knows.
    bot._checkin_state.update({"next_at": None, "sent_at": None})
    assert asyncio.run(bot.maybe_send_ling_checkin(telegram_bot, now=start + 4 * 3600)) is False
    assert generate.await_count == 2


def test_voice_without_transcript_skips_distress_check_on_bot_reply(monkeypatch):
    import asyncio
    import bot

    monkeypatch.setattr(bot, "generate_gemini_response", AsyncMock(return_value="aww that sounds so sad 🥺"))
    distress = MagicMock()
    monkeypatch.setattr(bot, "detect_and_report_ling_distress", distress)
    monkeypatch.setattr(bot, "spawn_background", lambda coro: coro.close())

    update = _mock_update(config.GIRLFRIEND_USER_ID)
    update.effective_message.message_id = 43
    update.effective_message.voice = SimpleNamespace(file_id="voice-2", mime_type="audio/ogg", duration=3)
    tg_file = MagicMock()
    tg_file.download_as_bytearray = AsyncMock(return_value=bytearray(b"OggS"))
    context = MagicMock()
    context.bot.get_file = AsyncMock(return_value=tg_file)

    asyncio.run(bot.handle_voice(update, context))

    update.effective_message.reply_text.assert_awaited_once_with("aww that sounds so sad 🥺")
    distress.assert_not_called()


# ──────────────────────────────────────────────
# Photos and voice notes use chat history and memory
# ──────────────────────────────────────────────
def _media_context(file_id):
    tg_file = MagicMock()
    tg_file.download_as_bytearray = AsyncMock(return_value=bytearray(b"\xff\xd8media"))
    context = MagicMock()
    context.bot.get_file = AsyncMock(return_value=tg_file)
    return context


def _prompt_text(contents):
    return "\n".join(p.text or "" for c in contents for p in c.parts if getattr(p, "text", None))


def test_photo_reply_sees_recent_chat_and_remembers_what_was_shown(monkeypatch):
    import asyncio
    import bot

    database.db_save_message(config.GIRLFRIEND_USER_ID, "user", "synthetic marker: i'm so hungry rn")
    seen = {}

    async def fake_gemini(contents, **kwargs):
        seen["prompt"] = _prompt_text(contents)
        seen["system"] = kwargs.get("system_instruction")
        return "REPLY: omg that looks so good, finally food!! 🍜\nPHOTO: a bowl of num banh chok noodles"

    monkeypatch.setattr(bot, "generate_gemini_response", fake_gemini)
    analyses = []
    monkeypatch.setattr(bot, "_schedule_memory_analysis", lambda *args: analyses.append(args))
    monkeypatch.setattr(bot, "spawn_background", lambda coro: coro.close())

    update = _mock_update(config.GIRLFRIEND_USER_ID)
    update.effective_message.message_id = 77
    update.effective_message.caption = "lunch"
    update.effective_message.photo = [SimpleNamespace(file_id="photo-1")]

    asyncio.run(bot.handle_photo(update, _media_context("photo-1")))

    assert "synthetic marker: i'm so hungry rn" in seen["prompt"]
    assert seen["system"] == config.SYSTEM_PROMPT_LINGLING
    update.effective_message.reply_text.assert_awaited_once_with("omg that looks so good, finally food!! 🍜")
    stored = [t["text"] for t in database.db_load_recent_history(config.GIRLFRIEND_USER_ID, limit=10)]
    assert stored[-2] == "[sent a photo: lunch] (photo shows: a bowl of num banh chok noodles)"
    assert analyses and "num banh chok" in analyses[0][4] and "lunch" in analyses[0][4]


def test_photo_reply_without_description_still_works(monkeypatch):
    import asyncio
    import bot

    monkeypatch.setattr(bot, "generate_gemini_response", AsyncMock(return_value="cute!! where is this? 🌸"))
    analyses = []
    monkeypatch.setattr(bot, "_schedule_memory_analysis", lambda *args: analyses.append(args))
    monkeypatch.setattr(bot, "spawn_background", lambda coro: coro.close())

    update = _mock_update(config.GIRLFRIEND_USER_ID)
    update.effective_message.message_id = 78
    update.effective_message.caption = None
    update.effective_message.photo = [SimpleNamespace(file_id="photo-2")]

    asyncio.run(bot.handle_photo(update, _media_context("photo-2")))

    update.effective_message.reply_text.assert_awaited_once_with("cute!! where is this? 🌸")
    stored = [t["text"] for t in database.db_load_recent_history(config.GIRLFRIEND_USER_ID, limit=10)]
    assert stored == ["[sent a photo]", "cute!! where is this? 🌸"]
    assert analyses == []


def test_voice_reply_sees_recent_chat(monkeypatch):
    import asyncio
    import bot

    database.db_save_message(config.GIRLFRIEND_USER_ID, "user", "synthetic marker: exam tomorrow")
    seen = {}

    async def fake_gemini(contents, **kwargs):
        seen["prompt"] = _prompt_text(contents)
        return "REPLY: you'll do great 💕\nTRANSCRIPT: i'm nervous"

    monkeypatch.setattr(bot, "generate_gemini_response", fake_gemini)
    monkeypatch.setattr(bot, "_schedule_memory_analysis", lambda *args: None)
    monkeypatch.setattr(bot, "spawn_background", lambda coro: coro.close())

    update = _mock_update(config.GIRLFRIEND_USER_ID)
    update.effective_message.message_id = 79
    update.effective_message.voice = SimpleNamespace(file_id="voice-9", mime_type="audio/ogg", duration=2)

    asyncio.run(bot.handle_voice(update, _media_context("voice-9")))

    assert "synthetic marker: exam tomorrow" in seen["prompt"]
    assert "TRANSCRIPT:" in seen["prompt"]


@pytest.mark.parametrize("text, expected", [
    ("REPLY: so pretty\nPHOTO: a sunset over the river", ("so pretty", "a sunset over the river")),
    ("PHOTO: a cat\nREPLY: awww", ("awww", "a cat")),
    ("just a plain reply", ("just a plain reply", None)),
])
def test_parse_photo_reply(text, expected):
    import bot

    assert bot.parse_photo_reply(text) == expected


# ──────────────────────────────────────────────
# Follow-ups: scheduled messages know what Ling told the bot recently
# ──────────────────────────────────────────────
def _seed_memory(category, key, content, at):
    database.db_save_long_term_memory(
        config.GIRLFRIEND_USER_ID, "lingling", category, key, content, created_at=at,
    )


def test_follow_up_context_lists_recent_plans_and_worries_only():
    import asyncio

    now = _pp_ts(2026, 12, 10, 15)
    _seed_memory("plan", "calculus_exam", "has a calculus exam on Friday", now - 1 * 86400)
    _seed_memory("problem", "sleep", "can't sleep well because of stress", now - 2 * 86400)
    _seed_memory("preference", "favorite_food", "loves num banh chok", now - 3600)
    _seed_memory("event", "old_trip", "went to Kampot", now - 20 * 86400)

    text = asyncio.run(ai_service.build_follow_up_context(config.GIRLFRIEND_USER_ID, now=now))

    assert "has a calculus exam on Friday" in text
    assert "can't sleep well because of stress" in text
    assert "(mentioned Wed 9 Dec)" in text
    assert "num banh chok" not in text      # a preference, not something to follow up on
    assert "Kampot" not in text             # too old


def test_follow_up_context_is_empty_without_recent_items():
    import asyncio

    assert asyncio.run(ai_service.build_follow_up_context(config.GIRLFRIEND_USER_ID, now=time.time())) == ""


def test_checkin_includes_follow_ups(monkeypatch):
    import asyncio

    now = _pp_ts(2026, 12, 10, 15)
    msgs = [{"role": "user", "text": "hi", "created_at": now - 3 * 3600}]
    bot, generate, telegram_bot = _setup_checkin(monkeypatch, msgs)
    monkeypatch.setattr(bot, "build_follow_up_context", AsyncMock(return_value="- (mentioned Wed 9 Dec) has an exam"))

    assert asyncio.run(bot.maybe_send_ling_checkin(telegram_bot, now=now)) is True
    directive = generate.await_args.kwargs["system_directive"]
    assert "has an exam" in directive
    assert "how it went" in directive


def test_checkin_still_sent_when_follow_ups_fail(monkeypatch):
    import asyncio

    now = _pp_ts(2026, 12, 10, 15)
    msgs = [{"role": "user", "text": "hi", "created_at": now - 3 * 3600}]
    bot, generate, telegram_bot = _setup_checkin(monkeypatch, msgs)
    monkeypatch.setattr(bot, "build_follow_up_context", AsyncMock(side_effect=RuntimeError("db")))

    assert asyncio.run(bot.maybe_send_ling_checkin(telegram_bot, now=now)) is True


@pytest.mark.parametrize("job", ["send_good_morning", "send_good_night"])
def test_morning_and_night_messages_include_follow_ups(monkeypatch, job):
    import asyncio
    import bot

    generate = AsyncMock(return_value="good morning ling 🌸")
    monkeypatch.setattr(bot, "generate_companion_response", generate)
    monkeypatch.setattr(bot, "build_follow_up_context", AsyncMock(return_value="- (mentioned Wed 9 Dec) has an exam"))
    tg = MagicMock()
    tg.send_message = AsyncMock()

    asyncio.run(getattr(bot, job)(tg))

    assert "has an exam" in generate.await_args.kwargs["system_directive"]


# ──────────────────────────────────────────────
# Ling's birthday (date comes from LING_BIRTHDAY in .env)
# ──────────────────────────────────────────────
@pytest.mark.parametrize("raw, expected", [
    ("01-06", (1, 6)), (" 1-6 ", (1, 6)), ("12-31", (12, 31)), ("02-29", (2, 29)), ("", None), (None, None),
])
def test_parse_month_day(raw, expected):
    assert config.parse_month_day(raw, "LING_BIRTHDAY") == expected


@pytest.mark.parametrize("raw", ["13-01", "02-30", "6 jan", "2026-01-06", "01/06"])
def test_parse_month_day_rejects_bad_dates(raw):
    with pytest.raises(ValueError):
        config.parse_month_day(raw, "LING_BIRTHDAY")


def test_is_ling_birthday(monkeypatch):
    monkeypatch.setattr(config, "LING_BIRTHDAY", (1, 6))
    assert config.is_ling_birthday(date(2027, 1, 6))
    assert not config.is_ling_birthday(date(2027, 1, 7))
    monkeypatch.setattr(config, "LING_BIRTHDAY", None)
    assert not config.is_ling_birthday(date(2027, 1, 6))
    # A 29 February birthday is celebrated on 28 February in other years.
    monkeypatch.setattr(config, "LING_BIRTHDAY", (2, 29))
    assert config.is_ling_birthday(date(2027, 2, 28))
    assert config.is_ling_birthday(date(2028, 2, 29))
    assert not config.is_ling_birthday(date(2028, 2, 28))


def _run_good_morning(monkeypatch, birthday, now):
    import asyncio
    import bot

    monkeypatch.setattr(config, "LING_BIRTHDAY", birthday)
    generate = AsyncMock(return_value="happy birthday ling!! 🎂")
    monkeypatch.setattr(bot, "generate_companion_response", generate)
    monkeypatch.setattr(bot, "build_follow_up_context", AsyncMock(return_value=""))
    tg = MagicMock()
    tg.send_message = AsyncMock()
    asyncio.run(bot.send_good_morning(tg, now=now))
    sent_to = [c.kwargs["chat_id"] for c in tg.send_message.await_args_list]
    return generate.await_args.kwargs["system_directive"], sent_to, tg


def test_birthday_morning_wishes_ling_and_reminds_yuke(monkeypatch):
    directive, sent_to, tg = _run_good_morning(monkeypatch, (1, 6), _pp_ts(2027, 1, 6, 7))

    assert "BIRTHDAY" in directive
    assert sent_to == [config.GIRLFRIEND_USER_ID, config.OWNER_USER_ID]
    assert "birthday" in tg.send_message.await_args_list[1].kwargs["text"].lower()


def test_normal_morning_has_no_birthday(monkeypatch):
    directive, sent_to, _ = _run_good_morning(monkeypatch, (1, 6), _pp_ts(2027, 1, 7, 7))

    assert "BIRTHDAY" not in directive
    assert sent_to == [config.GIRLFRIEND_USER_ID]


# ──────────────────────────────────────────────
# Delivery survives the Mac sleeping mid-reply
# ──────────────────────────────────────────────
def test_reply_is_retried_after_a_network_timeout(monkeypatch):
    import asyncio
    import bot
    from telegram.error import TimedOut

    monkeypatch.setattr(bot, "SEND_RETRY_DELAY_SECONDS", 0)
    message = MagicMock()
    message.reply_text = AsyncMock(side_effect=[TimedOut(), TimedOut(), None])

    asyncio.run(bot.reply_text_in_chunks(message, "hello ling"))

    assert message.reply_text.await_count == 3


def test_send_is_retried_after_a_network_error(monkeypatch):
    import asyncio
    import bot
    from telegram.error import NetworkError

    monkeypatch.setattr(bot, "SEND_RETRY_DELAY_SECONDS", 0)
    tg = MagicMock()
    tg.send_message = AsyncMock(side_effect=[NetworkError("connection reset"), None])

    asyncio.run(bot.send_text_in_chunks(tg, config.GIRLFRIEND_USER_ID, "good morning"))

    assert tg.send_message.await_count == 2


def test_bad_request_is_not_retried(monkeypatch):
    import asyncio
    import bot
    from telegram.error import BadRequest

    monkeypatch.setattr(bot, "SEND_RETRY_DELAY_SECONDS", 0)
    message = MagicMock()
    message.reply_text = AsyncMock(side_effect=BadRequest("message is too long"))

    with pytest.raises(BadRequest):
        asyncio.run(bot.reply_text_in_chunks(message, "hello"))
    assert message.reply_text.await_count == 1


def test_delivery_gives_up_after_the_last_attempt(monkeypatch):
    import asyncio
    import bot
    from telegram.error import TimedOut

    monkeypatch.setattr(bot, "SEND_RETRY_DELAY_SECONDS", 0)
    message = MagicMock()
    message.reply_text = AsyncMock(side_effect=TimedOut())

    with pytest.raises(TimedOut):
        asyncio.run(bot.reply_text_in_chunks(message, "hello"))
    assert message.reply_text.await_count == bot.SEND_ATTEMPTS
