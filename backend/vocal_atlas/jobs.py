"""Job tracking on top of RQ.

Every unit of work is a `job` row (stage, status, progress, counts) so the pipeline monitor can
show it; state changes are published as websocket events. Per-video stages chain themselves:
each stage enqueues the next one when it finishes. Heavy model stages go to the "gpu" queue.
"""
import importlib
import traceback
from datetime import datetime

from .config import get_settings
from .db import session_scope
from .events import publish
from .models import Job

VIDEO_STAGES = ["extract", "detect", "embed", "assign", "context", "predict"]
GPU_STAGES = {"embed", "context", "retrain"}


class JobCtx:
    def __init__(self, job_id: int, project_id: int, video_id: int | None, stage: str):
        self.job_id, self.project_id, self.video_id, self.stage = job_id, project_id, video_id, stage

    def progress(self, frac: float, **counts):
        with session_scope() as s:
            j = s.get(Job, self.job_id)
            j.progress = float(max(0.0, min(1.0, frac)))
            if counts:
                j.counts = {**(j.counts or {}), **counts}
        publish(self.project_id, "job", **_job_dict_by_id(self.job_id))


def _job_dict(j: Job) -> dict:
    return {
        "id": j.id,
        "project_id": j.project_id,
        "video_id": j.video_id,
        "stage": j.stage,
        "status": j.status,
        "progress": j.progress,
        "counts": j.counts or {},
        "error": j.error,
        "created_at": j.created_at,
        "finished_at": j.finished_at,
    }


def _job_dict_by_id(job_id: int) -> dict:
    with session_scope() as s:
        return _job_dict(s.get(Job, job_id))


def job_dict(j: Job) -> dict:
    return _job_dict(j)


def enqueue(project_id: int, video_id: int | None, stage: str, func: str, *args, queue: str | None = None):
    """Create a job row and run `func` (dotted path) with (ctx, *args), inline or via RQ."""
    with session_scope() as s:
        j = Job(project_id=project_id, video_id=video_id, stage=stage, status="queued")
        s.add(j)
        s.flush()
        job_id = j.id
    publish(project_id, "job", **_job_dict_by_id(job_id))
    q = queue or ("gpu" if stage in GPU_STAGES else "cpu")
    if get_settings().sync_jobs:
        execute(job_id, func, *args)
    else:
        from redis import Redis
        from rq import Queue

        rq_job = Queue(q, connection=Redis.from_url(get_settings().redis_url)).enqueue(
            execute, job_id, func, *args, job_timeout=6 * 3600
        )
        with session_scope() as s:
            s.get(Job, job_id).rq_id = rq_job.id
    return job_id


def _resolve(func: str):
    mod, name = func.rsplit(".", 1)
    return getattr(importlib.import_module(mod), name)


def execute(job_id: int, func: str, *args):
    with session_scope() as s:
        j = s.get(Job, job_id)
        j.status, j.started_at = "running", datetime.utcnow()
        ctx = JobCtx(j.id, j.project_id, j.video_id, j.stage)
    publish(ctx.project_id, "job", **_job_dict_by_id(job_id))
    try:
        result = _resolve(func)(ctx, *args)
        status, err = ("skipped" if result == "skipped" else "done"), None
    except Exception as e:  # recorded on the job row and shown in the monitor
        status, err = "failed", f"{e}\n{traceback.format_exc(limit=6)}"
        result = None
    with session_scope() as s:
        j = s.get(Job, job_id)
        j.status, j.error, j.finished_at = status, err, datetime.utcnow()
        if status == "done":
            j.progress = 1.0
    publish(ctx.project_id, "job", **_job_dict_by_id(job_id))
    if status == "failed" and get_settings().sync_jobs and getattr(execute, "raise_in_sync", False):
        raise RuntimeError(err)
    return result
