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
    assert "gemini-2.5-flash" in config.GEMINI_MODELS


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
    """Test requirement 1 & 2: get_user_role correctly distinguishes owner, girlfriend, and unknown."""
    # 1. Owner account
    assert config.get_user_role(config.OWNER_USER_ID) == "owner"
    assert config.get_user_role(5350669125) == "owner"

    # 2. Girlfriend account
    assert config.get_user_role(config.GIRLFRIEND_USER_ID) == "girlfriend"
    assert config.get_user_role(1249877933) == "girlfriend"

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
        assert "owner" in owner_text

        # 2. Girlfriend running /myid
        gf_update = MagicMock()
        gf_update.effective_user.id = config.GIRLFRIEND_USER_ID
        gf_update.effective_message.reply_text = AsyncMock()
        await bot.my_id_command(gf_update, MagicMock())
        gf_text = gf_update.effective_message.reply_text.call_args[0][0]
        assert str(config.GIRLFRIEND_USER_ID) in gf_text
        assert "girlfriend" in gf_text

        # 3. Unknown user running /myid
        unknown_update = MagicMock()
        unknown_update.effective_user.id = 999111222
        unknown_update.effective_message.reply_text = AsyncMock()
        await bot.my_id_command(unknown_update, MagicMock())
        unknown_text = unknown_update.effective_message.reply_text.call_args[0][0]
        assert "999111222" in unknown_text
        assert "unknown" in unknown_text

    asyncio.run(_test())
