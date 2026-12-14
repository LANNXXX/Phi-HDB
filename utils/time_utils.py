# -*- coding: utf-8 -*-
"""Time helpers for UTC+8 logging and metadata."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging

UTC_PLUS_8 = timezone(timedelta(hours=8))


class UTC8Formatter(logging.Formatter):
    """Logging formatter that always renders timestamps in UTC+8."""

    def formatTime(self, record, datefmt=None):
        dt = datetime.fromtimestamp(record.created, tz=timezone.utc).astimezone(UTC_PLUS_8)
        if datefmt:
            return dt.strftime(datefmt)
        return dt.strftime('%Y-%m-%d %H:%M:%S')


def now_utc8_iso() -> str:
    """Current time in UTC+8 ISO-8601 format."""
    return datetime.now(tz=UTC_PLUS_8).isoformat()
