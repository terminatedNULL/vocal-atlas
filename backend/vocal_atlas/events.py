"""Live progress events: published to Redis, relayed to browsers over a websocket."""
import json

import redis

from .config import get_settings

_r = None


def _redis():
    global _r
    if _r is None:
        _r = redis.Redis.from_url(get_settings().redis_url)
    return _r


def channel(project_id: int) -> str:
    return f"va:project:{project_id}"


def publish(_project_id: int, _type: str, **data):
    try:
        _redis().publish(channel(_project_id), json.dumps({"type": _type, **data}, default=str))
    except Exception:
        # Events are best-effort; processing must never fail because the UI is not listening.
        pass
