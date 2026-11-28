"""Structured JSON logging with secret redaction, and untrusted-text sanitising."""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

_SECRETS: set[str] = set()
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_KEY_PARAM = re.compile(r"(?i)\b(key|token|access_token|authorization)=([^&\s\"']+)")


def register_secret(value: str | None) -> None:
    if value and len(value) >= 6:
        _SECRETS.add(value)


def redact(text: str) -> str:
    for secret in _SECRETS:
        text = text.replace(secret, "***")
    return _KEY_PARAM.sub(lambda m: f"{m.group(1)}=***", text)


def sanitize_text(value, max_len: int = 2000) -> str | None:
    """Clean external text: drop control characters, collapse to a bounded length.

    Titles, descriptions and filenames from platforms are untrusted data.
    """
    if value is None:
        return None
    text = _CONTROL.sub(" ", str(value))
    text = text.replace("\r", " ").strip()
    if len(text) > max_len:
        text = text[:max_len]
    return text


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": redact(record.getMessage()),
        }
        extra = getattr(record, "data", None)
        if isinstance(extra, dict):
            payload["data"] = json.loads(redact(json.dumps(extra, default=str)))
        if record.exc_info:
            payload["exc"] = redact(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(log_dir: Path | None = None, verbose: bool = False) -> logging.Logger:
    logger = logging.getLogger("video_agent")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.INFO if verbose else logging.WARNING)
    console.setFormatter(_JsonFormatter())
    logger.addHandler(console)
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_dir / "video_agent.jsonl", encoding="utf-8")
        fh.setFormatter(_JsonFormatter())
        logger.addHandler(fh)
    return logger


def get_logger(name: str = "") -> logging.Logger:
    return logging.getLogger("video_agent" + (f".{name}" if name else ""))
