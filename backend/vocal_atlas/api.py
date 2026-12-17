"""FastAPI application: REST endpoints + a websocket that relays live pipeline events."""
import asyncio
import json
import secrets
import uuid
from pathlib import Path

from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from . import audio, clustering, context, encoders, exporter, learning, pipeline, sequences, versions
from .config import get_settings
from .db import get_db, init_db, session_scope
from .events import channel, publish
from .jobs import enqueue, job_dict
from .models import (STARTER_CONTEXTS, Call, Cluster, ContextLabel, Job, ModelVersion, Prediction, Project,
                     ReferenceCall, ShareToken, Upload, Video)
from .storage import storage

app = FastAPI(title="Vocal Atlas", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=get_settings().cors_origins.split(","), allow_methods=["*"],
                   allow_headers=["*"])


@app.on_event("startup")
def _startup():
    init_db()


# ---------------------------------------------------------------- schemas
class ProjectIn(BaseModel):
    name: str
    species: str
    setting: str = "field"
    freq_min_hz: float = 500.0
    freq_max_hz: float = 12000.0
    individuals: list[str] = Field(default_factory=list)
    contexts: list[str] = Field(default_factory=lambda: list(STARTER_CONTEXTS))
    encoder: str | None = None
    params: dict = Field(default_factory=dict)


class ProjectPatch(BaseModel):
    name: str | None = None
    species: str | None = None
    setting: str | None = None
    freq_min_hz: float | None = None
    freq_max_hz: float | None = None
    individuals: list[str] | None = None
    contexts: list[str] | None = None
    encoder: str | None = None
    params: dict | None = None


class UploadIn(BaseModel):
    filename: str
    size: int
    meta: dict = Field(default_factory=dict)
    kind: str = "video"  # video | audio_attachment
    target_video_id: int | None = None
    offset_s: float = 0.0


class LabelIn(BaseModel):
    start_s: float
    end_s: float
    label: str
    labeler: str | None = None


class CallLabelIn(BaseModel):
    label: str
    labeler: str | None = None


class CallPatch(BaseModel):
    individual: str | None = None
    caller_known: bool | None = None


class RefSampleIn(BaseModel):
    sample_start_s: float
    sample_end_s: float
    calls: list[dict]  # {onset_s, offset_s, call_type?, individual?}


def project_dict(p: Project) -> dict:
    return {k: getattr(p, k) for k in ("id", "name", "species", "setting", "freq_min_hz", "freq_max_hz", "individuals",
                                       "contexts", "encoder", "detector", "params", "is_demo", "created_at")}


def video_dict(v: Video) -> dict:
    return {k: getattr(v, k) for k in ("id", "project_id", "filename", "has_video", "duration_s", "meta", "warnings",
                                       "status", "created_at", "audio_override_key")} | {"probe": v.probe}


def _project(db, pid) -> Project:
    p = db.get(Project, pid)
    if not p:
        raise HTTPException(404, "project not found")
    return p


# ---------------------------------------------------------------- misc
@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/encoders")
def list_encoders():
    return {"available": encoders.availability(), "default": get_settings().default_encoder}


# ---------------------------------------------------------------- projects
@app.get("/api/projects")
def list_projects(db: Session = Depends(get_db)):
    out = []
    for p in db.scalars(select(Project).order_by(Project.id.desc())).all():
        d = project_dict(p)
        d["n_videos"] = db.scalar(select(func.count()).select_from(Video).where(Video.project_id == p.id))
        d["n_calls"] = db.scalar(select(func.count()).select_from(Call).where(Call.project_id == p.id))
        out.append(d)
    return out


@app.post("/api/projects")
def create_project(body: ProjectIn, db: Session = Depends(get_db)):
    if body.encoder and body.encoder not in encoders.ENCODERS:
        raise HTTPException(400, f"unknown encoder {body.encoder}")
    p = Project(**body.model_dump(exclude={"encoder"}), encoder=body.encoder or get_settings().default_encoder)
    db.add(p)
    db.commit()
    return project_dict(p)


@app.get("/api/projects/{pid}")
def get_project(pid: int, db: Session = Depends(get_db)):
    return project_dict(_project(db, pid))


@app.patch("/api/projects/{pid}")
def patch_project(pid: int, body: ProjectPatch, db: Session = Depends(get_db)):
    p = _project(db, pid)
    for k, v in body.model_dump(exclude_none=True).items():
        if k == "params":
            v = {**(p.params or {}), **v}
        setattr(p, k, v)
    db.commit()
    return project_dict(p)


@app.delete("/api/projects/{pid}")
def delete_project(pid: int, db: Session = Depends(get_db)):
    p = _project(db, pid)
    db.delete(p)
    db.commit()
    storage().delete_prefix(f"projects/{pid}")
    return {"deleted": pid}


@app.get("/api/projects/{pid}/summary")
def summary(pid: int, db: Session = Depends(get_db)):
    p = _project(db, pid)
    run = clustering.current_run(db, pid)
    head = versions.latest(db, pid, "context_head")
    status_counts = dict(db.execute(select(Video.status, func.count()).where(Video.project_id == pid)
                                    .group_by(Video.status)).all())
    return {
        "project": project_dict(p),
        "n_videos": sum(status_counts.values()),
        "video_status": status_counts,
        "n_calls": db.scalar(select(func.count()).select_from(Call).where(Call.project_id == pid)),
        "n_low_confidence": db.scalar(select(func.count()).select_from(Call).where(Call.project_id == pid,
                                                                                    Call.low_confidence.is_(True))),
        "n_human_labels": db.scalar(select(func.count()).select_from(ContextLabel).where(
            ContextLabel.project_id == pid, ContextLabel.source == "human")),
        "n_suggested_labels": db.scalar(select(func.count()).select_from(ContextLabel).where(
            ContextLabel.project_id == pid, ContextLabel.source != "human")),
        "hours": round((db.scalar(select(func.sum(Video.duration_s)).where(Video.project_id == pid)) or 0) / 3600, 3),
        "clustering": {"run_id": run.id, "created_at": run.created_at, **run.metrics} if run else None,
        "context_model": {"version": head.version, "created_at": head.created_at, **head.metrics} if head else None,
        "detection": pipeline.project_detection_metrics(pid),
        "warnings": sorted({w for ws in db.scalars(select(Video.warnings).where(Video.project_id == pid)).all()
                            for w in (ws or [])}),
        "vlm_configured": bool(get_settings().vlm_api_base),
    }


# ---------------------------------------------------------------- uploads (resumable, chunked)
def _upload_path(uid: str) -> Path:
    # Partial uploads always live on local disk; the finished file is then put into storage.
    return Path(get_settings().data_dir).resolve() / "uploads" / f"{uid}.part"


@app.post("/api/projects/{pid}/uploads")
def init_upload(pid: int, body: UploadIn, db: Session = Depends(get_db)):
    _project(db, pid)
    uid = uuid.uuid4().hex
    meta = {**body.meta, **({"offset_s": body.offset_s} if body.kind == "audio_attachment" else {})}
    db.add(Upload(id=uid, project_id=pid, filename=Path(body.filename).name, size=body.size, meta=meta,
                  kind=body.kind, target_video_id=body.target_video_id))
    db.commit()
    p = _upload_path(uid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.touch()
    return {"id": uid, "received": 0, "chunk_size": 8 * 1024 * 1024}


@app.get("/api/uploads/{uid}")
def upload_status(uid: str, db: Session = Depends(get_db)):
    u = db.get(Upload, uid)
    if not u:
        raise HTTPException(404)
    return {"id": u.id, "received": u.received, "size": u.size, "done": u.done}


@app.put("/api/uploads/{uid}")
async def upload_chunk(uid: str, request: Request, offset: int = Query(...)):
    with session_scope() as s:
        u = s.get(Upload, uid)
        if not u or u.done:
            raise HTTPException(404, "upload not found or finished")
        if offset != u.received:
            return JSONResponse({"received": u.received, "error": "offset mismatch"}, status_code=409)
    p = _upload_path(uid)
    n = 0
    with open(p, "r+b") as f:
        f.seek(offset)
        async for chunk in request.stream():
            f.write(chunk)
            n += len(chunk)
        f.truncate(offset + n)
    with session_scope() as s:
        u = s.get(Upload, uid)
        u.received = offset + n
        return {"received": u.received}


@app.post("/api/uploads/{uid}/complete")
def complete_upload(uid: str, db: Session = Depends(get_db)):
    u = db.get(Upload, uid)
    if not u:
        raise HTTPException(404)
    if u.received != u.size:
        raise HTTPException(400, f"incomplete: {u.received}/{u.size} bytes")
    src = _upload_path(uid)
    if u.kind == "audio_attachment":
        v = db.get(Video, u.target_video_id)
        if not v or v.project_id != u.project_id:
            raise HTTPException(400, "target video not in project")
        key = f"projects/{u.project_id}/videos/{v.id}/attached_audio{Path(u.filename).suffix}"
        storage().put_file(key, src)
        v.audio_override_key, v.audio_override_offset_s = key, float(u.meta.get("offset_s", 0.0))
        u.done = True
        db.commit()
        src.unlink(missing_ok=True)
        pipeline.start_video(u.project_id, v.id)
        return video_dict(v)
    v = Video(project_id=u.project_id, filename=u.filename, storage_key="", meta=u.meta)
    db.add(v)
    db.flush()
    key = f"projects/{u.project_id}/videos/{v.id}/original{Path(u.filename).suffix.lower()}"
    storage().put_file(key, src)
    v.storage_key = key
    u.done = True
    db.commit()
    src.unlink(missing_ok=True)
    publish(u.project_id, "video", id=v.id, status="uploaded")
    pipeline.start_video(u.project_id, v.id)
    db.refresh(v)
    return video_dict(v)


# ---------------------------------------------------------------- videos
@app.get("/api/projects/{pid}/videos")
def list_videos(pid: int, db: Session = Depends(get_db)):
    vids = db.scalars(select(Video).where(Video.project_id == pid).order_by(Video.id)).all()
    counts = dict(db.execute(select(Call.video_id, func.count()).where(Call.project_id == pid)
                             .group_by(Call.video_id)).all())
    return [video_dict(v) | {"n_calls": counts.get(v.id, 0)} for v in vids]


@app.get("/api/videos/{vid}")
def get_video(vid: int, db: Session = Depends(get_db)):
    v = db.get(Video, vid)
    if not v:
        raise HTTPException(404)
    return video_dict(v) | {"detection": pipeline.detection_metrics_for_video(vid)}


@app.patch("/api/videos/{vid}")
def patch_video(vid: int, meta: dict = Body(...), db: Session = Depends(get_db)):
    v = db.get(Video, vid)
    v.meta = {**(v.meta or {}), **meta}
    db.commit()
    return video_dict(v)


@app.delete("/api/videos/{vid}")
def delete_video(vid: int, db: Session = Depends(get_db)):
    v = db.get(Video, vid)
    pid = v.project_id
    db.delete(v)
    db.commit()
    storage().delete_prefix(f"projects/{pid}/videos/{vid}")
    return {"deleted": vid}


@app.post("/api/videos/{vid}/reprocess")
def reprocess(vid: int, from_stage: str = "extract", db: Session = Depends(get_db)):
    v = db.get(Video, vid)
    if from_stage not in ("extract", "detect", "embed", "assign", "context", "predict"):
        raise HTTPException(400)
    pipeline.start_video(v.project_id, vid, from_stage)
    return {"queued": vid}


@app.get("/api/videos/{vid}/media")
def video_media(vid: int, db: Session = Depends(get_db)):
    v = db.get(Video, vid)
    if not v or not v.storage_key:
        raise HTTPException(404, "no media (imported projects carry annotations only)")
    return FileResponse(storage().local_path(v.storage_key))


@app.get("/api/videos/{vid}/audio")
def video_audio(vid: int, channel: int = 0, start: float | None = None, end: float | None = None,
                db: Session = Depends(get_db)):
    """Whole extracted channel, or a [start, end) window (video time) for the paged player."""
    from .models import AudioSegment

    seg = db.scalars(select(AudioSegment).where(AudioSegment.video_id == vid, AudioSegment.channel == channel)).first()
    if not seg:
        raise HTTPException(404, "audio not extracted yet")
    path = storage().local_path(seg.storage_key)
    if start is None and end is None:
        return FileResponse(path, media_type="audio/wav")
    a = max(0.0, (start or 0.0) - seg.start_s)
    b = None if end is None else max(a, end - seg.start_s)
    y, sr = audio.load(path, a, b)
    return Response(audio.wav_bytes(y, sr), media_type="audio/wav", headers={"X-Sample-Rate": str(sr)})


@app.get("/api/videos/{vid}/calls")
def video_calls(vid: int, db: Session = Depends(get_db)):
    v = db.get(Video, vid)
    head = versions.latest(db, v.project_id, "context_head")
    preds = {}
    if head:
        preds = {p.call_id: p for p in db.scalars(select(Prediction).where(
            Prediction.model_version_id == head.id, Prediction.call_id.in_(
                select(Call.id).where(Call.video_id == vid)))).all()}
    calls = db.scalars(select(Call).where(Call.video_id == vid).order_by(Call.onset_s)).all()
    return [call_dict(c, preds.get(c.id)) for c in calls]


def call_dict(c: Call, p: Prediction | None = None) -> dict:
    d = {k: getattr(c, k) for k in ("id", "video_id", "onset_s", "offset_s", "freq_low_hz", "freq_high_hz",
                                    "confidence", "low_confidence", "individual", "caller_known", "cluster_label",
                                    "map_x", "map_y")}
    if p:
        d["prediction"] = {"top_context": p.top_context, "top_prob": p.top_prob, "probs": p.probs}
    return d


# ---------------------------------------------------------------- calls
@app.get("/api/projects/{pid}/calls/map")
def call_map(pid: int, db: Session = Depends(get_db)):
    head = versions.latest(db, pid, "context_head")
    q = select(Call.id, Call.video_id, Call.map_x, Call.map_y, Call.cluster_label, Call.individual, Call.onset_s,
               Call.low_confidence).where(Call.project_id == pid, Call.map_x.isnot(None))
    rows = db.execute(q).all()
    preds = dict(db.execute(select(Prediction.call_id, Prediction.top_context).where(
        Prediction.model_version_id == head.id)).all()) if head else {}
    cc = context.call_contexts(pid)
    return {"points": [{"id": r.id, "video_id": r.video_id, "x": r.map_x, "y": r.map_y, "cluster": r.cluster_label,
                        "individual": r.individual, "onset_s": r.onset_s, "low_confidence": r.low_confidence,
                        "context": cc[r.id]["primary"] if r.id in cc else None,
                        "predicted": preds.get(r.id)} for r in rows]}


@app.get("/api/calls/{cid}")
def get_call(cid: int, db: Session = Depends(get_db)):
    c = db.get(Call, cid)
    if not c:
        raise HTTPException(404)
    head = versions.latest(db, c.project_id, "context_head")
    p = db.scalars(select(Prediction).where(Prediction.call_id == cid, Prediction.model_version_id == head.id)
                   ).first() if head else None
    cc = context.call_contexts(c.project_id, call_ids=[cid]).get(cid)
    d = call_dict(c, p)
    d["contexts"] = sorted(cc["contexts"]) if cc else []
    d["responses"] = sorted(cc["responses"]) if cc else []
    d["video_filename"] = db.get(Video, c.video_id).filename
    d["detector_version_id"] = c.detector_version_id
    return d


def _call_audio(db, cid, pad=0.25):
    from .models import AudioSegment

    c = db.get(Call, cid)
    seg = db.get(AudioSegment, c.segment_id)
    proj = db.get(Project, c.project_id)
    y, sr = audio.load(storage().local_path(seg.storage_key), max(0, c.onset_s - seg.start_s - pad),
                       c.offset_s - seg.start_s + pad)
    return y, sr, proj


@app.get("/api/calls/{cid}/audio")
def call_audio(cid: int, db: Session = Depends(get_db)):
    y, sr, _ = _call_audio(db, cid)
    return Response(audio.wav_bytes(y, sr), media_type="audio/wav")


@app.get("/api/calls/{cid}/spectrogram.png")
def call_spec(cid: int, w: int = 256, h: int = 128, db: Session = Depends(get_db)):
    key = f"cache/spec/{cid}_{w}x{h}.png"
    st = storage()
    if st.exists(key):
        return FileResponse(st.local_path(key), media_type="image/png")
    y, sr, proj = _call_audio(db, cid, pad=0.05)
    png = audio.spectrogram_png(y, sr, proj.freq_min_hz, proj.freq_max_hz, w, h)
    st.put_bytes(key, png)
    return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=86400"})


@app.get("/api/calls/{cid}/clip.mp4")
def call_clip(cid: int):
    return Response(exporter.annotated_clip(cid), media_type="video/mp4",
                    headers={"Content-Disposition": f'attachment; filename="call_{cid}.mp4"'})


@app.patch("/api/calls/{cid}")
def patch_call(cid: int, body: CallPatch, db: Session = Depends(get_db)):
    c = db.get(Call, cid)
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(c, k, v)
    db.commit()
    return call_dict(c)


@app.post("/api/calls/{cid}/label")
def label_call(cid: int, body: CallLabelIn, db: Session = Depends(get_db)):
    c = db.get(Call, cid)
    db.add(ContextLabel(project_id=c.project_id, video_id=c.video_id, start_s=c.onset_s, end_s=c.offset_s,
                        label=body.label, source="human", labeler=body.labeler, call_id=c.id))
    db.commit()
    publish(c.project_id, "label", call_id=cid, label=body.label)
    triggered = learning.maybe_trigger_retrain(c.project_id)
    return {"ok": True, "retrain_queued": triggered}


# ---------------------------------------------------------------- context labels
@app.get("/api/videos/{vid}/labels")
def video_labels(vid: int, db: Session = Depends(get_db)):
    rows = db.scalars(select(ContextLabel).where(ContextLabel.video_id == vid).order_by(ContextLabel.start_s)).all()
    return [{k: getattr(r, k) for k in ("id", "start_s", "end_s", "label", "source", "labeler", "confidence",
                                        "accepted", "call_id")} for r in rows]


@app.post("/api/videos/{vid}/labels")
def add_label(vid: int, body: LabelIn, db: Session = Depends(get_db)):
    v = db.get(Video, vid)
    if body.end_s <= body.start_s:
        raise HTTPException(400, "end must be after start")
    lab = ContextLabel(project_id=v.project_id, video_id=vid, start_s=body.start_s, end_s=body.end_s,
                       label=body.label, source="human", labeler=body.labeler)
    db.add(lab)
    db.commit()
    publish(v.project_id, "label", video_id=vid, label=body.label)
    learning.maybe_trigger_retrain(v.project_id)
    return {"id": lab.id}


@app.patch("/api/labels/{lid}")
def review_label(lid: int, accepted: bool = Body(..., embed=True), db: Session = Depends(get_db)):
    lab = db.get(ContextLabel, lid)
    lab.accepted = accepted
    db.commit()
    return {"id": lid, "accepted": accepted}


@app.delete("/api/labels/{lid}")
def delete_label(lid: int, db: Session = Depends(get_db)):
    lab = db.get(ContextLabel, lid)
    db.delete(lab)
    db.commit()
    return {"deleted": lid}


# ---------------------------------------------------------------- reference annotations (detection eval)
@app.get("/api/videos/{vid}/references")
def get_refs(vid: int, db: Session = Depends(get_db)):
    rows = db.scalars(select(ReferenceCall).where(ReferenceCall.video_id == vid).order_by(ReferenceCall.onset_s)).all()
    return [{k: getattr(r, k) for k in ("id", "onset_s", "offset_s", "call_type", "individual", "sample_start_s",
                                        "sample_end_s")} for r in rows]


@app.put("/api/videos/{vid}/references")
def set_refs(vid: int, body: RefSampleIn, db: Session = Depends(get_db)):
    db.query(ReferenceCall).filter(ReferenceCall.video_id == vid).delete()
    for c in body.calls:
        db.add(ReferenceCall(video_id=vid, onset_s=c["onset_s"], offset_s=c["offset_s"], call_type=c.get("call_type"),
                             individual=c.get("individual"), sample_start_s=body.sample_start_s,
                             sample_end_s=body.sample_end_s))
    db.commit()
    pipeline.attach_truth_types(vid)
    return pipeline.detection_metrics_for_video(vid)


@app.get("/api/projects/{pid}/detection-metrics")
def det_metrics(pid: int):
    return pipeline.project_detection_metrics(pid) or {}


# ---------------------------------------------------------------- jobs / global steps
@app.get("/api/projects/{pid}/jobs")
def list_jobs(pid: int, limit: int = 500, db: Session = Depends(get_db)):
    rows = db.scalars(select(Job).where(Job.project_id == pid).order_by(Job.id.desc()).limit(limit)).all()
    return [job_dict(j) for j in rows]


GLOBAL = {"recluster": "vocal_atlas.clustering.job_recluster", "retrain": "vocal_atlas.learning.job_retrain",
          "sequences": "vocal_atlas.sequences.job_sequences"}


@app.post("/api/projects/{pid}/run/{step}")
def run_global(pid: int, step: str):
    if step not in GLOBAL:
        raise HTTPException(400)
    if pipeline._global_pending(pid, step):
        return {"queued": False, "reason": "already queued"}
    return {"queued": True, "job_id": enqueue(pid, None, step, GLOBAL[step], pid)}


# ---------------------------------------------------------------- analysis views
@app.get("/api/projects/{pid}/repertoire")
def repertoire(pid: int, db: Session = Depends(get_db)):
    run = clustering.current_run(db, pid)
    if not run:
        return {"run": None, "call_types": []}
    hm = context.heatmap(pid)
    top = {}
    for c in hm["cells"]:
        if c["p_context_given_type"]:
            top.setdefault(c["call_type"], []).append(c)
    labeled = {t["label"]: t["n_labeled"] for t in hm["call_types"]}
    rows = db.scalars(select(Cluster).where(Cluster.run_id == run.id).order_by(Cluster.label)).all()
    counts = dict(db.execute(select(Call.cluster_label, func.count()).where(Call.project_id == pid)
                             .group_by(Call.cluster_label)).all())
    out = []
    for c in rows:
        cells = sorted(top.get(c.label, []), key=lambda x: -(x["p_context_given_type"] or 0))[:3]
        n_lab = labeled.get(c.label, 0)
        out.append({"id": c.id, "label": c.label, "name": c.name, "size": counts.get(c.label, c.size),
                    "fit_size": c.size, "stability": c.stability, "medoid_call_id": c.medoid_call_id,
                    "confounds": c.confounds, "n_labeled": n_lab,
                    "sufficiency": {"calls": "ok" if c.size >= 30 else "low",
                                    "labels": "insufficient" if n_lab < 10 else ("low" if n_lab < 30 else "ok")},
                    "top_contexts": [{"context": x["context"], "p": x["p_context_given_type"], "ci": x["p_ci"],
                                      "significant": x["significant"]} for x in cells]})
    return {"run": {"id": run.id, "created_at": run.created_at, **run.metrics},
            "unassigned": counts.get(-1, 0), "call_types": out}


@app.patch("/api/clusters/{cid}")
def rename_cluster(cid: int, name: str = Body(..., embed=True), db: Session = Depends(get_db)):
    c = db.get(Cluster, cid)
    c.name = name
    db.commit()
    return {"id": cid, "name": name}


@app.get("/api/clusters/{run_label}/examples")
def cluster_examples(run_label: int, project_id: int, n: int = 12, db: Session = Depends(get_db)):
    ids = db.scalars(select(Call.id).where(Call.project_id == project_id, Call.cluster_label == run_label)
                     .order_by(func.random()).limit(n)).all()
    return ids


@app.get("/api/projects/{pid}/heatmap")
def get_heatmap(pid: int, sources: str = "human"):
    return context.heatmap(pid, tuple(x for x in sources.split(",") if x))


@app.get("/api/projects/{pid}/learning-curve")
def get_learning_curve(pid: int):
    return learning.learning_curve(pid)


@app.get("/api/projects/{pid}/label-queue")
def get_label_queue(pid: int, n: int = 12, strategy: str = "uncertainty", pool: str = "all",
                    db: Session = Depends(get_db)):
    ids = learning.label_queue(pid, n, strategy, pool=pool)
    head = versions.latest(db, pid, "context_head")
    preds = {p.call_id: p for p in db.scalars(select(Prediction).where(
        Prediction.model_version_id == head.id, Prediction.call_id.in_(ids)))} if head else {}
    calls = {c.id: c for c in db.scalars(select(Call).where(Call.id.in_(ids))).all()}
    return [call_dict(calls[i], preds.get(i)) | {"entropy": preds[i].entropy if i in preds else None}
            for i in ids if i in calls]


@app.get("/api/videos/{vid}/translate")
def translate(vid: int, db: Session = Depends(get_db)):
    v = db.get(Video, vid)
    return learning.translate_video(v.project_id, vid)


@app.get("/api/projects/{pid}/sequences")
def get_sequences(pid: int, live: bool = False):
    if live:
        return sequences.analyse(pid)
    return sequences.latest(pid) or {"status": "not computed yet"}


@app.get("/api/projects/{pid}/model-versions")
def model_versions(pid: int, db: Session = Depends(get_db)):
    rows = db.scalars(select(ModelVersion).where(ModelVersion.project_id == pid).order_by(ModelVersion.id)).all()
    return [{k: getattr(r, k) for k in ("id", "kind", "name", "version", "params", "metrics", "created_at")}
            for r in rows]


# ---------------------------------------------------------------- export / import / share
@app.get("/api/projects/{pid}/export/calls.csv")
def export_csv(pid: int):
    return PlainTextResponse(exporter.calls_csv(pid), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="project_{pid}_calls.csv"'})


@app.get("/api/projects/{pid}/export/bundle.json")
def export_bundle(pid: int):
    return JSONResponse(json.loads(json.dumps(exporter.bundle(pid), default=str)),
                        headers={"Content-Disposition": f'attachment; filename="project_{pid}_bundle.json"'})


@app.post("/api/projects/import")
def import_bundle(data: dict = Body(...)):
    try:
        return {"project_id": exporter.import_bundle(data)}
    except (ValueError, KeyError) as e:
        raise HTTPException(400, f"bad bundle: {e}")


@app.post("/api/projects/{pid}/share")
def share(pid: int, db: Session = Depends(get_db)):
    tok = secrets.token_urlsafe(24)
    db.add(ShareToken(token=tok, project_id=pid))
    db.commit()
    return {"token": tok}


@app.get("/api/shared/{token}")
def shared(token: str, db: Session = Depends(get_db)):
    t = db.get(ShareToken, token)
    if not t:
        raise HTTPException(404)
    pid = t.project_id
    return {"summary": summary(pid, db), "repertoire": repertoire(pid, db), "heatmap": context.heatmap(pid),
            "learning_curve": learning.learning_curve(pid), "sequences": sequences.latest(pid)}


@app.post("/api/demo/seed")
def seed_demo(videos: int = 8, minutes: float = 2.0):
    from .seed import seed_demo as _seed

    return {"project_id": _seed(videos, minutes)}


# ---------------------------------------------------------------- websocket
@app.websocket("/api/projects/{pid}/ws")
async def ws(websocket: WebSocket, pid: int):
    import redis.asyncio as aioredis

    await websocket.accept()
    r = aioredis.from_url(get_settings().redis_url)
    ps = r.pubsub()
    await ps.subscribe(channel(pid))
    try:
        while True:
            msg = await ps.get_message(ignore_subscribe_messages=True, timeout=1.0)
            if msg and msg.get("type") == "message":
                await websocket.send_text(msg["data"].decode())
            await asyncio.sleep(0.05)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        await ps.unsubscribe(channel(pid))
        await r.aclose()


# ---------------------------------------------------------------- frontend (production build)
_dist = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if _dist.exists():
    app.mount("/assets", StaticFiles(directory=_dist / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404)
        f = _dist / path
        return FileResponse(f if path and f.is_file() else _dist / "index.html")
