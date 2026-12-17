"""Model-version bookkeeping: every derived artifact points at one of these rows."""
import json

from sqlalchemy import func, select

from .models import ModelVersion


def get_or_create(s, project_id: int, kind: str, name: str, params: dict) -> ModelVersion:
    """Same kind+name+params -> same version row (reproducible); otherwise a new version number."""
    canon = json.loads(json.dumps(params, sort_keys=True, default=str))
    rows = s.scalars(
        select(ModelVersion).where(
            ModelVersion.project_id == project_id, ModelVersion.kind == kind, ModelVersion.name == name
        )
    ).all()
    for r in rows:
        if r.params == canon:
            return r
    return new(s, project_id, kind, name, canon)


def new(s, project_id: int, kind: str, name: str, params: dict, metrics: dict | None = None) -> ModelVersion:
    n = s.scalar(
        select(func.count()).select_from(ModelVersion).where(
            ModelVersion.project_id == project_id, ModelVersion.kind == kind
        )
    )
    mv = ModelVersion(project_id=project_id, kind=kind, name=name, version=(n or 0) + 1, params=params,
                      metrics=metrics or {})
    s.add(mv)
    s.flush()
    return mv


def latest(s, project_id: int, kind: str) -> ModelVersion | None:
    return s.scalars(
        select(ModelVersion)
        .where(ModelVersion.project_id == project_id, ModelVersion.kind == kind)
        .order_by(ModelVersion.id.desc())
        .limit(1)
    ).first()
