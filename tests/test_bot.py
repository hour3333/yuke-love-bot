"""
Unit tests for Yuke's Love Bot (@rlsyukelinglingbot).
Verifies configuration, database fallbacks, memory clearing,
regex patterns, and milestone calculations.
"""

import os
import re
import time
from datetime import date
import pytest

# Ensure environment variables exist for tests
os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")
os.environ.setdefault("GEMINI_API_KEY", "test_gemini_key")

import config
import database
import ai_service


def test_config_constants():
    """Verify core authorization IDs and settings."""
    assert config.LING_CHAT_ID == 1249877933
    assert config.YUKE_CHAT_ID == 5350669125
    assert config.LING_CHAT_ID in config.AUTHORIZED_CHAT_IDS
    assert config.YUKE_CHAT_ID in config.AUTHORIZED_CHAT_IDS
    assert config.TIMEZONE.zone == "Asia/Phnom_Penh"
    assert "gemini-3.6-flash" in config.GEMINI_MODELS


def test_database_in_memory_fallback():
    """Test in-memory message saving and loading when database is offline or unset."""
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


def test_milestone_math():
    """Verify relationship milestone calculation logic."""
    start_date = date(config.RELATIONSHIP_START_YEAR, config.RELATIONSHIP_START_MONTH, config.RELATIONSHIP_START_DAY)
    assert start_date == date(2025, 9, 19)

    # Exactly 50 days later
    day_50 = date.fromordinal(start_date.toordinal() + 50)
    assert (day_50 - start_date).days == 50
    assert (day_50 - start_date).days % 50 == 0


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
    from unittest.mock import AsyncMock, MagicMock

    async def _test():
        handler_called = False

        @bot.authorized_only
        async def sample_handler(update, context):
            nonlocal handler_called
            handler_called = True

        # Scenario 1: Unknown user
        mock_unknown_update = MagicMock()
        mock_unknown_update.effective_user.id = 9876543210
        mock_unknown_update.effective_message.reply_text = AsyncMock()

        handler_called = False
        await sample_handler(mock_unknown_update, MagicMock())
        assert handler_called is False
        mock_unknown_update.effective_message.reply_text.assert_called_once_with(
            "Sorry, this is a private bot. ❤️"
        )

        # Scenario 2: Owner account
        mock_owner_update = MagicMock()
        mock_owner_update.effective_user.id = config.OWNER_USER_ID
        mock_owner_update.effective_message.reply_text = AsyncMock()

        handler_called = False
        await sample_handler(mock_owner_update, MagicMock())
        assert handler_called is True
        mock_owner_update.effective_message.reply_text.assert_not_called()

        # Scenario 3: Girlfriend account
        mock_gf_update = MagicMock()
        mock_gf_update.effective_user.id = config.GIRLFRIEND_USER_ID
        mock_gf_update.effective_message.reply_text = AsyncMock()

        handler_called = False
        await sample_handler(mock_gf_update, MagicMock())
        assert handler_called is True
        mock_gf_update.effective_message.reply_text.assert_not_called()

    asyncio.run(_test())


def test_role_restricted_features():
    """Test requirement 4 & 6: Owner cannot access girlfriend-only, and girlfriend cannot access owner-only."""
    import asyncio
    import bot
    from unittest.mock import AsyncMock, MagicMock

    async def _test():
        # 1. /report is Owner-only
        mock_gf_update = MagicMock()
        mock_gf_update.effective_user.id = config.GIRLFRIEND_USER_ID
        mock_gf_update.effective_message.reply_text = AsyncMock()

        await bot.ling_report_command(mock_gf_update, MagicMock())
        mock_gf_update.effective_message.reply_text.assert_called_once_with("This report is only for Yuke 💕")

        # 2. /callyuke is Girlfriend-only
        mock_owner_update = MagicMock()
        mock_owner_update.effective_user.id = config.OWNER_USER_ID
        mock_owner_update.effective_message.reply_text = AsyncMock()

        await bot.call_yuke_command(mock_owner_update, MagicMock())
        mock_owner_update.effective_message.reply_text.assert_called_once_with("This command is only for Ling 💕")

    asyncio.run(_test())


def test_myid_command_all_three_accounts():
    """Test requirement 8: /myid works for owner, girlfriend, and unknown accounts."""
    import asyncio
    import bot
    from unittest.mock import AsyncMock, MagicMock

    async def _test():
        # 1. Owner running /myid
        owner_update = MagicMock()
        owner_update.effective_user.id = config.OWNER_USER_ID
        owner_update.effective_message.reply_text = AsyncMock()
        await bot.my_id_command(owner_update, MagicMock())
        owner_text = owner_update.effective_message.reply_text.call_args[0][0]
        assert str(config.OWNER_USER_ID) in owner_text
        assert "YUKE" in owner_text.upper()

        # 2. Girlfriend running /myid
        gf_update = MagicMock()
        gf_update.effective_user.id = config.GIRLFRIEND_USER_ID
        gf_update.effective_message.reply_text = AsyncMock()
        await bot.my_id_command(gf_update, MagicMock())
        gf_text = gf_update.effective_message.reply_text.call_args[0][0]
        assert str(config.GIRLFRIEND_USER_ID) in gf_text
        assert "LINGLING" in gf_text.upper()

        # 3. Unknown user running /myid
        unknown_update = MagicMock()
        unknown_update.effective_user.id = 999111222
        unknown_update.effective_message.reply_text = AsyncMock()
        await bot.my_id_command(unknown_update, MagicMock())
        unknown_text = unknown_update.effective_message.reply_text.call_args[0][0]
        assert "999111222" in unknown_text
        assert "UNKNOWN" in unknown_text.upper()

    asyncio.run(_test())


def test_whoami_command_all_three_accounts():
    """Test /whoami returns exact requested format: user ID and detected role."""
    import asyncio
    import bot
    from unittest.mock import AsyncMock, MagicMock

    async def _test():
        # 1. Yuke
        yuke_update = MagicMock()
        yuke_update.effective_user.id = config.OWNER_USER_ID
        yuke_update.effective_message.reply_text = AsyncMock()
        await bot.whoami_command(yuke_update, MagicMock())
        yuke_text = yuke_update.effective_message.reply_text.call_args[0][0]
        assert yuke_text == f"Your Telegram ID: {config.OWNER_USER_ID}\nDetected role: YUKE"

        # 2. Lingling
        ling_update = MagicMock()
        ling_update.effective_user.id = config.GIRLFRIEND_USER_ID
        ling_update.effective_message.reply_text = AsyncMock()
        await bot.whoami_command(ling_update, MagicMock())
        ling_text = ling_update.effective_message.reply_text.call_args[0][0]
        assert ling_text == f"Your Telegram ID: {config.GIRLFRIEND_USER_ID}\nDetected role: LINGLING"

        # 3. Unknown
        unk_update = MagicMock()
        unk_update.effective_user.id = 888777666
        unk_update.effective_message.reply_text = AsyncMock()
        await bot.whoami_command(unk_update, MagicMock())
        unk_text = unk_update.effective_message.reply_text.call_args[0][0]
        assert unk_text == "Your Telegram ID: 888777666\nDetected role: UNKNOWN"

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
             patch("ai_service.db_get_memories_for_user", return_value=mock_memories), \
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

        # Check facts saved
        facts = database.db_get_facts(uid)
        assert any("accounting exam on Friday" in f for f in facts)

        # Check memories saved
        mems = database.db_get_memories_for_user(uid)
        assert any("chapter 5" in m["content"] for m in mems)

        # Check profile updated
        prof = database.db_get_user_profile(uid)
        assert "accounting exam" in prof.get("ongoing_topics", [])
        assert "exam anxiety" in prof.get("recurring_concerns", [])






def test_reminders_persistence_and_parsing():
    import uuid
    import bot
    when, text = bot._parse_remind_args(["23:59", "drink", "water"])
    assert text == "drink water" and when.tzinfo is not None
    with pytest.raises(ValueError):
        bot._parse_remind_args(["2000-01-01", "10:00", "past"])
    with pytest.raises(ValueError):
        bot._parse_remind_args(["10:00"])

    rid = uuid.uuid4().hex
    assert database.db_add_reminder(rid, "eat dinner", time.time() + 60)
    assert any(r["id"] == rid for r in database.db_get_pending_reminders())
    database.db_mark_reminder_sent(rid)
    assert not any(r["id"] == rid for r in database.db_get_pending_reminders())
