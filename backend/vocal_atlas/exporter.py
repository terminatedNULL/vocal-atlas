"""Export (CSV, JSON bundle, annotated clips) and re-import of JSON bundles."""
import csv
import io
import subprocess
import tempfile
from pathlib import Path

from sqlalchemy import select

from . import versions
from .clustering import current_run
from .db import session_scope
from .models import Call, Cluster, ContextLabel, ModelVersion, Prediction, Project, ReferenceCall, Video
from .storage import storage

BUNDLE_VERSION = 1
PROJECT_FIELDS = ["name", "species", "setting", "freq_min_hz", "freq_max_hz", "individuals", "contexts", "encoder",
                  "detector", "params"]
CALL_FIELDS = ["onset_s", "offset_s", "freq_low_hz", "freq_high_hz", "confidence", "low_confidence", "individual",
               "caller_known", "cluster_label", "true_type"]


def calls_csv(project_id: int) -> str:
    with session_scope() as s:
        run = current_run(s, project_id)
        names = {c.label: c.name for c in s.scalars(select(Cluster).where(Cluster.run_id == run.id))} if run else {}
        head = versions.latest(s, project_id, "context_head")
        preds = {p.call_id: p for p in s.scalars(select(Prediction).where(
            Prediction.model_version_id == head.id))} if head else {}
        rows = s.execute(select(Call, Video.filename).join(Video, Video.id == Call.video_id)
                         .where(Call.project_id == project_id).order_by(Video.id, Call.onset_s)).all()
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["call_id", "video", "onset_s", "offset_s", "freq_low_hz", "freq_high_hz", "detection_confidence",
                    "low_confidence", "individual", "call_type", "call_type_name", "predicted_context",
                    "predicted_probability", "detector_version", "clustering_version", "context_model_version"])
        for c, fn in rows:
            p = preds.get(c.id)
            w.writerow([c.id, fn, f"{c.onset_s:.4f}", f"{c.offset_s:.4f}", round(c.freq_low_hz), round(c.freq_high_hz),
                        f"{c.confidence:.3f}", c.low_confidence, c.individual or "", c.cluster_label,
                        names.get(c.cluster_label, "") if c.cluster_label >= 0 else "",
                        p.top_context if p else "", f"{p.top_prob:.3f}" if p else "", c.detector_version_id,
                        run.model_version_id if run else "", head.id if head else ""])
    return buf.getvalue()


def bundle(project_id: int) -> dict:
    with session_scope() as s:
        proj = s.get(Project, project_id)
        vids = s.scalars(select(Video).where(Video.project_id == project_id).order_by(Video.id)).all()
        vix = {v.id: i for i, v in enumerate(vids)}
        calls = s.scalars(select(Call).where(Call.project_id == project_id).order_by(Call.video_id, Call.onset_s)).all()
        cix = {c.id: i for i, c in enumerate(calls)}
        labels = s.scalars(select(ContextLabel).where(ContextLabel.project_id == project_id)
                           .order_by(ContextLabel.video_id, ContextLabel.start_s, ContextLabel.id)).all()
        refs = s.scalars(select(ReferenceCall).join(Video, Video.id == ReferenceCall.video_id)
                         .where(Video.project_id == project_id).order_by(ReferenceCall.video_id,
                                                                         ReferenceCall.onset_s)).all()
        run = current_run(s, project_id)
        clusters = s.scalars(select(Cluster).where(Cluster.run_id == run.id).order_by(Cluster.label)).all() if run else []
        mvs = s.scalars(select(ModelVersion).where(ModelVersion.project_id == project_id).order_by(ModelVersion.id)).all()
        return {
            "format": "vocal-atlas-bundle", "version": BUNDLE_VERSION,
            "project": {k: getattr(proj, k) for k in PROJECT_FIELDS},
            "videos": [{"filename": v.filename, "duration_s": v.duration_s, "meta": v.meta, "warnings": v.warnings}
                       for v in vids],
            "calls": [{"video": vix[c.video_id], **{k: getattr(c, k) for k in CALL_FIELDS}} for c in calls],
            "context_labels": [{"video": vix[lab.video_id], "start_s": lab.start_s, "end_s": lab.end_s,
                                "label": lab.label, "source": lab.source, "labeler": lab.labeler,
                                "confidence": lab.confidence, "accepted": lab.accepted,
                                "call": cix.get(lab.call_id) if lab.call_id else None} for lab in labels],
            "reference_calls": [{"video": vix[r.video_id], "onset_s": r.onset_s, "offset_s": r.offset_s,
                                 "call_type": r.call_type, "individual": r.individual,
                                 "sample_start_s": r.sample_start_s, "sample_end_s": r.sample_end_s} for r in refs],
            "call_types": [{"label": c.label, "name": c.name, "size": c.size, "stability": c.stability}
                           for c in clusters],
            "model_versions": [{"kind": m.kind, "name": m.name, "version": m.version, "params": m.params,
                                "metrics": m.metrics} for m in mvs],
        }


def import_bundle(data: dict, name_suffix: str = " (imported)") -> int:
    if data.get("format") != "vocal-atlas-bundle":
        raise ValueError("not a Vocal Atlas bundle")
    with session_scope() as s:
        proj = Project(**{**data["project"], "name": data["project"]["name"] + name_suffix})
        s.add(proj)
        s.flush()
        vids = []
        for v in data["videos"]:
            vv = Video(project_id=proj.id, filename=v["filename"], storage_key="", duration_s=v["duration_s"],
                       meta=v["meta"], warnings=v.get("warnings", []), status="imported", has_video=False)
            s.add(vv)
            vids.append(vv)
        s.flush()
        calls = []
        for c in data["calls"]:
            cc = Call(project_id=proj.id, video_id=vids[c["video"]].id, **{k: c[k] for k in CALL_FIELDS})
            s.add(cc)
            calls.append(cc)
        s.flush()
        for lab in data["context_labels"]:
            s.add(ContextLabel(project_id=proj.id, video_id=vids[lab["video"]].id, start_s=lab["start_s"],
                               end_s=lab["end_s"], label=lab["label"], source=lab["source"], labeler=lab["labeler"],
                               confidence=lab["confidence"], accepted=lab["accepted"],
                               call_id=calls[lab["call"]].id if lab.get("call") is not None else None))
        for r in data["reference_calls"]:
            s.add(ReferenceCall(video_id=vids[r["video"]].id, **{k: v for k, v in r.items() if k != "video"}))
        for m in data.get("model_versions", []):
            s.add(ModelVersion(project_id=proj.id, kind=m["kind"], name=m["name"], version=m["version"],
                               params=m["params"], metrics={**m["metrics"], "imported": True}))
        return proj.id


def annotated_clip(call_id: int, pad_s: float = 1.5) -> bytes:
    with session_scope() as s:
        c = s.get(Call, call_id)
        v = s.get(Video, c.video_id)
        run = current_run(s, c.project_id)
        name = None
        if run and c.cluster_label >= 0:
            cl = s.scalars(select(Cluster).where(Cluster.run_id == run.id, Cluster.label == c.cluster_label)).first()
            name = cl.name if cl else None
        head = versions.latest(s, c.project_id, "context_head")
        p = s.scalars(select(Prediction).where(Prediction.call_id == c.id, Prediction.model_version_id == head.id)
                      ).first() if head else None
        text = f"{name or 'unassigned'}"
        if p:
            text += f" - predicts {p.top_context} ({p.top_prob * 100:.0f}%)"
        src = storage().local_path(v.storage_key)
        t0 = max(0.0, c.onset_s - pad_s)
        dur = c.offset_s - c.onset_s + 2 * pad_s
        call_on = c.onset_s - t0
        call_off = c.offset_s - t0
        has_video = v.has_video
    safe = text.replace("\\", "").replace("'", "").replace(":", " ").replace("%", "\\%")
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "clip.mp4"
        if has_video:
            vf = (f"drawtext=text='{safe}':x=10:y=10:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.6,"
                  f"drawbox=x=0:y=ih-8:w=iw:h=8:color=yellow@0.9:t=fill:enable='between(t,{call_on:.3f},{call_off:.3f})'")
            cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.3f}", "-i", str(src), "-t", f"{dur:.3f}", "-vf", vf,
                   "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", "-b:a", "256k", str(out)]
        else:
            cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.3f}", "-i", str(src), "-t", f"{dur:.3f}", "-f", "lavfi",
                   "-i", "color=c=black:s=640x120", "-filter_complex",
                   f"[1:v]drawtext=text='{safe}':x=10:y=40:fontsize=20:fontcolor=white[v]", "-map", "[v]", "-map",
                   "0:a", "-shortest", "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", str(out)]
        subprocess.run(cmd, check=True)
        return out.read_bytes()
