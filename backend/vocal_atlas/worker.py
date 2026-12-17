"""RQ worker. `python -m vocal_atlas.worker cpu` or `python -m vocal_atlas.worker gpu cpu`."""
import sys

from redis import Redis
from rq import Queue, Worker

from .config import get_settings
from .db import init_db


def main():
    queues = sys.argv[1:] or ["cpu", "gpu"]
    init_db()
    conn = Redis.from_url(get_settings().redis_url)
    Worker([Queue(q, connection=conn) for q in queues], connection=conn).work(with_scheduler=False)


if __name__ == "__main__":
    main()
