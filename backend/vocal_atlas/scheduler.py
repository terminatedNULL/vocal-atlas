"""Scheduled global steps. Every VA_SCHEDULE_INTERVAL_S seconds, per project:
- re-cluster when the number of embedded calls grew by >= 10% (or 30 calls) since the current run;
- retrain the context head when enough new human labels arrived (see learning.maybe_trigger_retrain).
Re-clustering itself queues sequence analysis and a retrain."""
import time

from sqlalchemy import func, select

from .clustering import MIN_CALLS, current_run
from .config import get_settings
from .db import init_db, session_scope
from .jobs import enqueue
from .learning import maybe_trigger_retrain
from .models import Call, Project
from .pipeline import _global_pending


def tick():
    with session_scope() as s:
        projects = s.scalars(select(Project.id)).all()
    for pid in projects:
        with session_scope() as s:
            n = s.scalar(select(func.count()).select_from(Call).where(Call.project_id == pid))
            run = current_run(s, pid)
            last_n = run.n_calls if run else 0
        if n >= MIN_CALLS and (n - last_n) >= max(30, 0.1 * last_n) and not _global_pending(pid, "recluster"):
            enqueue(pid, None, "recluster", "vocal_atlas.clustering.job_recluster", pid)
        else:
            maybe_trigger_retrain(pid)


def main():
    init_db()
    every = get_settings().schedule_interval_s
    while True:
        try:
            tick()
        except Exception as e:  # keep the scheduler alive
            print("scheduler error:", e, flush=True)
        time.sleep(every)


if __name__ == "__main__":
    main()
