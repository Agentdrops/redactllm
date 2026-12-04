"""Read ``REDACTLLM_*`` settings from the process environment or a ``.env`` file.

No dependency on python-dotenv. The first ``.env`` found in the current directory or one of its
parents is read once, and only its ``REDACTLLM_*`` keys are used. A real environment variable always
wins over the file. Nothing is written to ``os.environ``.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger("redactllm")

PREFIX = "REDACTLLM_"
_cache: Optional[Dict[str, str]] = None
_lock = threading.Lock()


def _find_env_file() -> Optional[Path]:
    try:
        here = Path.cwd()
    except OSError:
        return None
    for folder in (here, *here.parents):
        candidate = folder / ".env"
        if candidate.is_file():
            return candidate
    return None


def parse(text: str) -> Dict[str, str]:
    """Parse ``KEY=VALUE`` lines: comments, blank lines, ``export`` and quotes are handled."""
    out: Dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if key:
            out[key] = value
    return out


def _file_values() -> Dict[str, str]:
    global _cache
    if _cache is None:
        with _lock:
            if _cache is None:
                values: Dict[str, str] = {}
                path = _find_env_file()
                if path is not None:
                    try:
                        parsed = parse(path.read_text(encoding="utf-8"))
                        values = {k: v for k, v in parsed.items() if k.startswith(PREFIX)}
                    except (OSError, UnicodeDecodeError) as exc:
                        logger.warning("redactllm: could not read %s: %s", path, exc)
                _cache = values
    return _cache


def get(key: str) -> Optional[str]:
    """Value of ``key`` from the environment, else from ``.env``, else ``None``."""
    value = os.environ.get(key)
    if value is not None:
        return value
    return _file_values().get(key)


def clear_cache() -> None:
    """Forget the ``.env`` contents so the next lookup reads the file again."""
    global _cache
    with _lock:
        _cache = None
