"""Async exponential-backoff retry decorator."""

from __future__ import annotations

import asyncio
import functools
import logging
from typing import Callable, Type

logger = logging.getLogger(__name__)


def retry(
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple[Type[Exception], ...] = (Exception,),
):
    """Decorator: retry an async function with exponential backoff on specified exceptions."""

    def decorator(fn: Callable):
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            wait = delay
            last_exc: Exception | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return await fn(*args, **kwargs)
                except exceptions as e:
                    last_exc = e
                    if attempt < max_attempts:
                        logger.warning(
                            "Attempt %d/%d failed (%s). Retrying in %.1fs...",
                            attempt,
                            max_attempts,
                            type(e).__name__,
                            wait,
                        )
                        await asyncio.sleep(wait)
                        wait *= backoff
            raise last_exc  # type: ignore[misc]

        return wrapper

    return decorator
