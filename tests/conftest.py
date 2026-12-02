"""Umumiy fixture'lar.

Bazaga bog'liq testlar `TEST_DATABASE_URL` berilganda ishlaydi, aks holda o'tkazib yuboriladi.
Misol: TEST_DATABASE_URL=postgresql+psycopg://kassa@127.0.0.1:55432/kassa_test uv run pytest
Redis testlari `TEST_REDIS_URL` (standart: redis://localhost:6379/15) da, har testdan oldin
faqat `kassa3:*` kalitlari o'chiriladi.
"""

from __future__ import annotations

import os

import pytest

TEST_DB = os.environ.get("TEST_DATABASE_URL")
TEST_REDIS = os.environ.get("TEST_REDIS_URL", "redis://localhost:6379/15")
requires_db = pytest.mark.skipif(not TEST_DB, reason="TEST_DATABASE_URL berilmagan")

# Ilova modullari import qilinishidan oldin: testlar haqiqiy bazaga tegmasin
os.environ["REDIS_URL"] = TEST_REDIS
if TEST_DB:
    os.environ["DATABASE_URL"] = TEST_DB
os.environ.setdefault("DATA_DIR", "/tmp/kassa-test-data")

pytest_plugins = ["tests.webutil"]
