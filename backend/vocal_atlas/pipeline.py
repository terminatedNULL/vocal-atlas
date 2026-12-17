"""Per-video pipeline: extract -> detect -> embed -> assign -> context -> predict.

Each stage is its own tracked job and enqueues the next one, so the monitor shows every video moving
through the lanes. Only re-clustering, retraining and sequence analysis are global; they run on a
schedule (see scheduler.py) and never block uploads.
"""
import numpy as np
from sqlalchemy import delete, func, select

from . import audio, detect, versions
from .db import session_scope
from .encoders import EncoderUnavailable, get_encoder
from .events import publish
from .jobs import enqueue
from .models import AudioSegment, Call, ClusteringRun, Embedding, Job, Project, ReferenceCall, Video
from .storage import storage

P = "vocal_atlas.pipeline."


def start_video(project_id: int, video_id: int, from_stage: str = "extract"):
    with session_scope() as s:
        v = s.get(Video, video_id)
        v.status = "queued"
    enqueue(project_id, video_id, from_stage, P + f"stage_{from_stage}", video_id)


def _set_status(video_id, status):
    with session_scope() as s:
        v = s.get(Video, video_id)
        v.status = status
        pid = v.project_id
    publish(pid, "video", id=video_id, status=status)


# ---------------------------------------------------------------- extract
def stage_extract(ctx, video_id: int):
    _set_status(video_id, "extracting")
    with session_scope() as s:
        v = s.get(Video, video_id)
        proj = s.get(Project, v.project_id)
        src_key = v.audio_override_key or v.storage_key
        fmin, fmax = proj.freq_min_hz, proj.freq_max_hz
        offset = v.audio_override_offset_s if v.audio_override_key else 0.0
        video_key = v.storage_key
    st = storage()
    src = st.local_path(src_key)
    vprobe = audio.ffprobe(st.local_path(video_key))
    probe = audio.ffprobe(src) if src_key != video_key else vprobe
    warnings = audio.quality_warnings(probe, fmin, fmax)
    ctx.progress(0.2)
    out_dir = st.writable_path(f"projects/{ctx.project_id}/videos/{video_id}/audio/x").parent
    chans = audio.extract_channels(src, out_dir)
    if not chans:
        with session_scope() as s:
            v = s.get(Video, video_id)
            v.warnings, v.status = warnings, "failed"
        raise RuntimeError("no audio track")
    with session_scope() as s:
        s.execute(delete(AudioSegment).where(AudioSegment.video_id == video_id))
        v = s.get(Video, video_id)
        v.probe = {"streams": [{k: x.get(k) for k in ("codec_type", "codec_name", "sample_rate", "channels",
                                                       "width", "height", "duration")} for x in vprobe["streams"]],
                   "format": {k: vprobe.get("format", {}).get(k) for k in ("format_name", "duration")}}
        v.has_video = audio.has_video_stream(vprobe)
        v.warnings = warnings
        dur = float(vprobe.get("format", {}).get("duration") or chans[0]["duration_s"])
        v.duration_s = dur
        for c in chans:
            key = f"projects/{ctx.project_id}/videos/{video_id}/audio/{c['path'].name}"
            st.commit(key)
            s.add(AudioSegment(video_id=video_id, channel=c["channel"], storage_key=key,
                               sample_rate=c["sample_rate"], start_s=offset, duration_s=c["duration_s"],
                               codec=c["codec"]))
    ctx.progress(1.0, channels=len(chans), sample_rate=chans[0]["sample_rate"], warnings=len(warnings))
    enqueue(ctx.project_id, video_id, "detect", P + "stage_detect", video_id)


def primary_segment(s, video_id) -> AudioSegment | None:
    return s.scalars(select(AudioSegment).where(AudioSegment.video_id == video_id)
                     .order_by(AudioSegment.channel).limit(1)).first()


# ---------------------------------------------------------------- detect
def stage_detect(ctx, video_id: int):
    _set_status(video_id, "detecting")
    with session_scope() as s:
        proj = s.get(Project, ctx.project_id)
        seg = primary_segment(s, video_id)
        params = {k: proj.param(k, d) for k, d in detect.DEFAULTS.items()}
        params.update(fmin=proj.freq_min_hz, fmax=proj.freq_max_hz)
        mv = versions.get_or_create(s, proj.id, "detector", proj.detector, params)
        mv_id, seg_id, seg_key, seg_start = mv.id, seg.id, seg.storage_key, seg.start_s
        fmin, fmax = proj.freq_min_hz, proj.freq_max_hz
    path = storage().local_path(seg_key)
    dets = detect.detect_energy(path, fmin, fmax, params, progress=lambda f: ctx.progress(f * 0.9))
    with session_scope() as s:
        s.execute(delete(Call).where(Call.video_id == video_id))
        s.add_all(
            Call(project_id=ctx.project_id, video_id=video_id, segment_id=seg_id,
                 onset_s=d.onset_s + seg_start, offset_s=d.offset_s + seg_start,
                 freq_low_hz=d.freq_low_hz, freq_high_hz=d.freq_high_hz, confidence=d.confidence,
                 low_confidence=d.confidence < params["det_low_conf"], detector_version_id=mv_id)
            for d in dets
        )
    attach_truth_types(video_id)
    pr = detection_metrics_for_video(video_id)
    ctx.progress(1.0, calls=len(dets), low_confidence=sum(d.confidence < params["det_low_conf"] for d in dets),
                 **({"precision": round(pr["precision"], 3), "recall": round(pr["recall"], 3)} if pr else {}))
    publish(ctx.project_id, "calls", video_id=video_id, n=len(dets))
    enqueue(ctx.project_id, video_id, "embed", P + "stage_embed", video_id)


def attach_truth_types(video_id: int):
    """If exhaustive reference annotations exist, copy their call types onto matching detections
    (true_type is evaluation-only: it feeds the ARI score, never training)."""
    with session_scope() as s:
        refs = s.scalars(select(ReferenceCall).where(ReferenceCall.video_id == video_id)).all()
        if not refs:
            return
        calls = s.scalars(select(Call).where(Call.video_id == video_id).order_by(Call.onset_s)).all()
        ref_iv = sorted(((r.onset_s, r.offset_s, r.call_type) for r in refs if r.call_type))
        j = 0
        for c in calls:
            best, best_iou = None, 0.3
            while j < len(ref_iv) and ref_iv[j][1] < c.onset_s - 5:
                j += 1
            for r0, r1, t in ref_iv[j : j + 20]:
                inter = max(0, min(c.offset_s, r1) - max(c.onset_s, r0))
                if inter <= 0:
                    continue
                iou = inter / (max(c.offset_s, r1) - min(c.onset_s, r0))
                if iou > best_iou:
                    best, best_iou = t, iou
            c.true_type = best


def detection_metrics_for_video(video_id: int) -> dict | None:
    with session_scope() as s:
        refs = s.scalars(select(ReferenceCall).where(ReferenceCall.video_id == video_id)).all()
        if not refs:
            return None
        a, b = refs[0].sample_start_s, refs[0].sample_end_s
        calls = s.scalars(select(Call).where(Call.video_id == video_id, Call.onset_s >= a,
                                             Call.offset_s <= b)).all()
        det = [(c.onset_s, c.offset_s) for c in calls]
        ref = [(r.onset_s, r.offset_s) for r in refs if r.onset_s >= a and r.offset_s <= b]
    m = detect.precision_recall(det, ref)
    m["sample_s"] = b - a
    return m


def project_detection_metrics(project_id: int) -> dict | None:
    with session_scope() as s:
        vids = s.scalars(select(ReferenceCall.video_id).join(Video, Video.id == ReferenceCall.video_id)
                         .where(Video.project_id == project_id).distinct()).all()
    tot = {"tp": 0, "fp": 0, "fn": 0, "sample_s": 0.0}
    for vid in vids:
        m = detection_metrics_for_video(vid)
        if m:
            for k in tot:
                tot[k] += m[k]
    if not vids:
        return None
    tp, fp, fn = tot["tp"], tot["fp"], tot["fn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {**tot, "precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "videos": len(vids)}


# ---------------------------------------------------------------- embed
def encoder_version(s, proj):
    enc = get_encoder(proj.encoder)
    params = {**enc.params(), "fmin": proj.freq_min_hz, "fmax": proj.freq_max_hz}
    return enc, versions.get_or_create(s, proj.id, "encoder", enc.name, params)


def stage_embed(ctx, video_id: int):
    _set_status(video_id, "embedding")
    with session_scope() as s:
        proj = s.get(Project, ctx.project_id)
        enc, mv = encoder_version(s, proj)
        seg = primary_segment(s, video_id)
        seg_key, seg_start = seg.storage_key, seg.start_s
        calls = s.execute(select(Call.id, Call.onset_s, Call.offset_s).where(Call.video_id == video_id)
                          .order_by(Call.onset_s)).all()
        done = set(s.scalars(select(Embedding.call_id).join(Call, Call.id == Embedding.call_id)
                             .where(Call.video_id == video_id, Embedding.model_version_id == mv.id)).all())
        mv_id, fmin, fmax = mv.id, proj.freq_min_hz, proj.freq_max_hz
    todo = [c for c in calls if c.id not in done]
    path = storage().local_path(seg_key)
    B = 256
    for i in range(0, len(todo), B):
        batch = todo[i : i + B]
        try:
            X = enc.embed_calls(path, [(c.onset_s - seg_start, c.offset_s - seg_start) for c in batch], fmin, fmax)
        except EncoderUnavailable as e:
            raise RuntimeError(f"Encoder '{enc.name}' unavailable: {e}") from e
        with session_scope() as s:
            s.add_all(Embedding(call_id=c.id, model_version_id=mv_id, vector=X[k].tolist())
                      for k, c in enumerate(batch))
        ctx.progress((i + len(batch)) / max(1, len(todo)), embedded=i + len(batch))
    ctx.progress(1.0, embedded=len(todo), encoder=enc.name)
    enqueue(ctx.project_id, video_id, "assign", P + "stage_assign", video_id)


# ---------------------------------------------------------------- assign
def stage_assign(ctx, video_id: int):
    from . import clustering

    _set_status(video_id, "assigning")
    with session_scope() as s:
        proj = s.get(Project, ctx.project_id)
        _, mv = encoder_version(s, proj)
        run = s.scalars(select(ClusteringRun).where(ClusteringRun.project_id == proj.id,
                                                    ClusteringRun.is_current.is_(True),
                                                    ClusteringRun.encoder_version_id == mv.id)).first()
        run_id = run.id if run else None
        n_emb = s.scalar(select(func.count()).select_from(Embedding).join(Call, Call.id == Embedding.call_id)
                         .where(Call.project_id == proj.id, Embedding.model_version_id == mv.id))
    if run_id:
        n = clustering.assign_incremental(run_id, video_id)
        ctx.progress(1.0, assigned=n["assigned"], unassigned=n["unassigned"])
    else:
        ctx.progress(1.0, waiting_for_first_clustering=True)
        if n_emb >= clustering.MIN_CALLS and not _global_pending(ctx.project_id, "recluster"):
            enqueue(ctx.project_id, None, "recluster", "vocal_atlas.clustering.job_recluster", ctx.project_id)
    enqueue(ctx.project_id, video_id, "context", P + "stage_context", video_id)


def _global_pending(project_id, stage) -> bool:
    with session_scope() as s:
        return bool(s.scalar(select(func.count()).select_from(Job).where(
            Job.project_id == project_id, Job.stage == stage, Job.status.in_(["queued", "running"]))))


# ---------------------------------------------------------------- context
def stage_context(ctx, video_id: int):
    from . import vlm

    _set_status(video_id, "context")
    n = vlm.suggest_for_video(ctx, video_id)
    if n is None:
        ctx.progress(1.0, vlm="not configured")
    else:
        ctx.progress(1.0, vlm_suggestions=n)
    enqueue(ctx.project_id, video_id, "predict", P + "stage_predict", video_id)


# ---------------------------------------------------------------- predict
def stage_predict(ctx, video_id: int):
    from . import learning

    n = learning.predict_video(ctx.project_id, video_id)
    ctx.progress(1.0, predicted=n if n is not None else 0, **({} if n is not None else {"model": "not trained yet"}))
    _set_status(video_id, "ready")
    publish(ctx.project_id, "video_ready", id=video_id)


def video_calls_array(s, video_id):
    rows = s.execute(select(Call.id, Call.onset_s, Call.offset_s, Call.cluster_label).where(
        Call.video_id == video_id).order_by(Call.onset_s)).all()
    return np.array([[r.onset_s, r.offset_s] for r in rows]) if rows else np.zeros((0, 2)), rows
