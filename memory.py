"""Short-term conversation memory for the cloud vision model.

The cloud API is stateless, so "memory" means resending recent exchanges with
each request. We keep TEXT ONLY (what the user asked and what we answered),
never old images, so history costs a few hundred bytes per turn instead of a
full JPEG.

Memory lives in RAM only: it is lost on restart, expires after a period of
inactivity, and can be cleared on demand (the "forget" voice command).

Settings (environment variables, all optional):
    MEMORY_TURNS   how many past exchanges to keep   (default 6, 0 = off)
    MEMORY_TTL_S   seconds of inactivity before it is forgotten (default 300)
"""

import os
import threading
import time

MAX_TURNS = int(os.environ.get("MEMORY_TURNS", "6"))
TTL_S = float(os.environ.get("MEMORY_TTL_S", "300"))
MAX_CHARS = 300                      # long answers (e.g. a read sign) are truncated

_lock = threading.Lock()
_turns = []                          # list of (user_text, answer)
_last_used = 0.0


def _expire():
    """Clears stored conversation turns if the inactivity TTL has elapsed.

    Note:
        Caller must acquire `_lock` before calling this function.
    """
    global _last_used
    if _turns and time.monotonic() - _last_used > TTL_S:
        _turns.clear()


def history():
    """Retrieves active conversation history formatted as Ollama chat messages.

    Automatically expires stale entries before building the message list.

    Returns:
        list[dict]: Alternating `"user"` and `"assistant"` message dictionaries
            (e.g., `[{"role": "user", "content": ...}, {"role": "assistant", "content": ...}]`),
            or an empty list if memory is disabled, empty, or expired.
    """
    if MAX_TURNS <= 0:
        return []
    with _lock:
        _expire()
        messages = []
        for user_text, answer in _turns:
            messages.append({"role": "user", "content": user_text})
            messages.append({"role": "assistant", "content": answer})
        return messages


def add(user_text, answer):
    """Stores a completed user-assistant exchange in short-term memory.

    Truncates both strings to `MAX_CHARS`, trims the buffer to the newest
    `MAX_TURNS` exchanges, and resets the inactivity timer.

    Args:
        user_text (str): The prompt or question sent by the user.
        answer (str): The non-empty response returned by the vision model.
    """
    global _last_used
    if MAX_TURNS <= 0 or not answer:
        return
    with _lock:
        _expire()
        _turns.append((user_text[:MAX_CHARS], answer[:MAX_CHARS]))
        del _turns[:-MAX_TURNS]      # keep only the newest MAX_TURNS
        _last_used = time.monotonic()


def clear():
    """Immediately wipes all stored conversation turns from memory."""
    with _lock:
        _turns.clear()
