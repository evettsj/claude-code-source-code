"""Structured logging setup."""

from __future__ import annotations

import json
import logging
import logging.config
from datetime import datetime, timezone
from typing import Optional


class StructuredFormatter(logging.Formatter):
    """Formats log records as JSON lines for file output."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "name": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry)


class HumanFormatter(logging.Formatter):
    COLORS = {
        "DEBUG": "\033[36m",
        "INFO": "\033[32m",
        "WARNING": "\033[33m",
        "ERROR": "\033[31m",
        "CRITICAL": "\033[35m",
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, "")
        prefix = f"{color}[{record.levelname}]{self.RESET}"
        return f"{prefix} {record.name}: {record.getMessage()}"


def setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """Configure root logger with console (human-readable) and optional file (JSON) handlers."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    handlers: dict = {
        "console": {
            "class": "logging.StreamHandler",
            "stream": "ext://sys.stderr",
            "formatter": "human",
        }
    }
    if log_file:
        handlers["file"] = {
            "class": "logging.FileHandler",
            "filename": log_file,
            "formatter": "structured",
        }

    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "human": {"()": HumanFormatter},
                "structured": {"()": StructuredFormatter},
            },
            "handlers": handlers,
            "root": {
                "level": numeric_level,
                "handlers": list(handlers.keys()),
            },
        }
    )
    return logging.getLogger("orchestrated_agi")


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
