"""Umumiy fixture'lar.

Bazaga bog'liq testlar `TEST_DATABASE_URL` berilganda ishlaydi, aks holda o'tkazib yuboriladi.
Misol: TEST_DATABASE_URL=postgresql+psycopg://kassa@127.0.0.1:55432/kassa_test uv run pytest
"""

from __future__ import annotations

import os

import pytest

TEST_DB = os.environ.get("TEST_DATABASE_URL")
requires_db = pytest.mark.skipif(not TEST_DB, reason="TEST_DATABASE_URL berilmagan")
