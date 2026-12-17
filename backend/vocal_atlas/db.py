import os
from contextlib import contextmanager

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from .config import get_settings


class Base(DeclarativeBase):
    pass


_engine = None
_Session = None
_pid = None


def engine():
    global _engine, _Session, _pid
    if _engine is not None and _pid != os.getpid():
        # Forked (RQ runs each job in a child process): never reuse the parent's connections.
        _engine.dispose(close=False)
        _engine = None
    if _engine is None:
        _pid = os.getpid()
        _engine = create_engine(get_settings().database_url, pool_pre_ping=True, future=True)
        _Session = sessionmaker(bind=_engine, expire_on_commit=False)
    return _engine


def SessionLocal():
    engine()
    return _Session()


def reset_engine():
    """Forget the cached engine (tests switch databases)."""
    global _engine, _Session
    if _engine is not None:
        _engine.dispose()
    _engine, _Session = None, None


@contextmanager
def session_scope():
    s = SessionLocal()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()


def init_db(drop: bool = False):
    from . import models  # noqa: F401  (register tables)

    eng = engine()
    with eng.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    if drop:
        Base.metadata.drop_all(eng)
    Base.metadata.create_all(eng)


def get_db():
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()
