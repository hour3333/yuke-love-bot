import os

import pytest

os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")
os.environ.setdefault("GEMINI_API_KEY", "test_gemini_key")

import database


@pytest.fixture(scope="session", autouse=True)
def isolated_sqlite_db(tmp_path_factory):
    """Run all tests against a fresh temp SQLite DB instead of the real data/bot_memory.db."""
    database.SQLITE_DB_PATH = str(tmp_path_factory.mktemp("db") / "test.db")
    database.init_db()
    yield
