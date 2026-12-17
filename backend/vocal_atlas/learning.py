"""Context model ("translator"), learning curve and active learning.

- A calibrated linear head on frozen call embeddings predicts a distribution over contexts.
- Train/test splits are by recording session: a fixed, hash-chosen set of held-out videos is used for
  every model version, so versions are compared on the same sessions.
- Each retrain is a new model_version with metrics (held-out accuracy vs a shuffled-label baseline,
  calibration error, labeled count, cluster stability) -> the learning curve.
- The labeling queue serves the calls the model is least sure about, spread across call types.
"""
import hashlib
import io
import pickle
from collections import Counter

import numpy as np
from sqlalchemy import delete, func, select

from . import versions
from .clustering import current_run, load_embeddings
from .context import call_contexts, human_label_count
from .db import session_scope
from .events import publish
from .models import Call, Cluster, ContextLabel, Embedding, ModelVersion, Prediction, Project, Video
from .storage import storage

DEFAULTS = {"retrain_every": 25, "heldout_frac": 0.25, "min_labels": 20, "label_sources": ["human"]}


def is_heldout(project_id: int, video_id: int, frac: float) -> bool:
    h = int(hashlib.sha1(f"{project_id}:{video_id}".encode()).hexdigest(), 16) % 1000
    return h < frac * 1000


def _h(project_id, video_id):
    return int(hashlib.sha1(f"{project_id}:{video_id}".encode()).hexdigest(), 16) % 1000


def heldout_videos(s, proj) -> set[int]:
    """Held-out sessions, frozen once the project has >= 4 videos so every later model version is
    scored on the same recordings. Videos added after the freeze join the held-out set by a stable
    hash rule (about `heldout_frac` of them)."""
    frac = proj.param("heldout_frac", DEFAULTS["heldout_frac"])
    vids = s.scalars(select(Video.id).where(Video.project_id == proj.id).order_by(Video.id)).all()
    split = (proj.params or {}).get("split")
    if split:
        held = set(split["heldout"]) & set(vids)
        held |= {v for v in vids if v > split["seen_max_id"] and is_heldout(proj.id, v, frac)}
        return held
    if len(vids) < 2:
        return set()
    held = {v for v in vids if is_heldout(proj.id, v, frac)}
    need = max(2 if len(vids) >= 4 else 1, int(np.ceil(frac * len(vids))))
    for v in sorted(vids, key=lambda v: _h(proj.id, v)):
        if len(held) >= need:
            break
        held.add(v)
    if len(held) >= len(vids):
        held = {sorted(vids, key=lambda v: _h(proj.id, v))[0]}
    if len(vids) >= 4:
        proj.params = {**(proj.params or {}), "split": {"heldout": sorted(held), "seen_max_id": max(vids)}}
    return held


def has_enough_labels(project_id: int) -> bool:
    with session_scope() as s:
        proj = s.get(Project, project_id)
        need = proj.param("min_labels", DEFAULTS["min_labels"])
    return human_label_count(project_id) >= 1 and len(call_contexts(project_id)) >= need


def _ece(probs, y, bins=10):
    conf = probs.max(1)
    pred = probs.argmax(1)
    ece = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(ece)


def _fit(X, y, seed=0):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    base = LogisticRegression(C=0.5, max_iter=3000)
    counts = Counter(y)
    if len(counts) >= 2 and min(counts.values()) >= 3:
        clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    else:
        clf = base
    model = make_pipeline(StandardScaler(), clf)
    model.fit(X, y)
    return model


def training_data(project_id: int, train_call_ids=None):
    """Labeled calls -> (call_ids, X, y, video_ids) using the project's current encoder."""
    from .pipeline import encoder_version

    with session_scope() as s:
        proj = s.get(Project, project_id)
        sources = tuple(proj.param("label_sources", DEFAULTS["label_sources"]))
        _, enc_mv = encoder_version(s, proj)
        enc_id = enc_mv.id
    cc = call_contexts(project_id, sources)
    ids = [c for c, v in cc.items() if v["primary"]]
    if train_call_ids is not None:
        keep = set(train_call_ids)
        ids = [c for c in ids if c in keep]
    with session_scope() as s:
        call_ids, X = load_embeddings(s, project_id, enc_id, ids)
    y = np.array([cc[c]["primary"] for c in call_ids])
    vids = np.array([cc[c]["video"] for c in call_ids])
    return call_ids, X, y, vids, enc_id


def evaluate(project_id: int, call_ids, X, y, vids, seed=0) -> tuple[dict, object | None]:
    from sklearn.metrics import accuracy_score, f1_score, log_loss

    with session_scope() as s:
        proj = s.get(Project, project_id)
        held = heldout_videos(s, proj)
    test = np.array([v in held for v in vids])
    train = ~test
    m = {"n_labeled": int(len(y)), "n_train": int(train.sum()), "n_test": int(test.sum()),
         "heldout_sessions": sorted(int(v) for v in held), "classes": sorted(set(y.tolist()))}
    if train.sum() < 5 or len(set(y[train])) < 2:
        m["status"] = "not enough labeled training calls"
        return m, None
    model = _fit(X[train], y[train], seed)
    classes = list(model.classes_)
    if test.sum() >= 3:
        known = np.array([t in classes for t in y[test]])
        Xt, yt = X[test][known], y[test][known]
        if len(yt):
            pr = model.predict_proba(Xt)
            yi = np.array([classes.index(t) for t in yt])
            m["heldout_accuracy"] = float(accuracy_score(yt, model.classes_[pr.argmax(1)]))
            m["heldout_macro_f1"] = float(f1_score(yt, model.classes_[pr.argmax(1)], average="macro"))
            m["heldout_top3"] = float(np.mean([yi[i] in np.argsort(-pr[i])[:3] for i in range(len(yi))]))
            m["heldout_log_loss"] = float(log_loss(yi, pr, labels=list(range(len(classes)))))
            m["ece"] = _ece(pr, yi)
            m["majority_baseline"] = float(max(Counter(y[train]).values()) / train.sum())
            # shuffled-label baseline: same pipeline trained on permuted labels
            rng = np.random.default_rng(seed)
            accs = []
            for _ in range(3):
                sm = _fit(X[train], rng.permutation(y[train]), seed)
                accs.append(float(accuracy_score(yt, sm.predict(Xt))))
            m["shuffled_baseline_accuracy"] = float(np.mean(accs))
    m["status"] = "ok"
    return m, model


def retrain(project_id: int, train_call_ids=None, record=True, seed=0) -> dict:
    call_ids, X, y, vids, enc_id = training_data(project_id, train_call_ids)
    if len(call_ids) == 0:
        return {"status": "no labeled calls"}
    metrics, model = evaluate(project_id, call_ids, X, y, vids, seed)
    if model is None or not record:
        return metrics
    # Final model for serving: refit on all labeled data (held-out sessions included) once evaluated.
    final = _fit(X, y, seed)
    ensemble = _fit_ensemble(X, y, list(final.classes_), seed)
    with session_scope() as s:
        run = current_run(s, project_id)
        if run:
            stab = s.scalars(select(Cluster.stability).where(Cluster.run_id == run.id)).all()
            metrics["cluster_stability"] = float(np.mean([x for x in stab if x is not None])) if stab else None
            metrics["n_clusters"] = len(stab)
        metrics["n_calls"] = int(s.scalar(select(func.count()).select_from(Call).where(Call.project_id == project_id)))
        mv = versions.new(s, project_id, "context_head", "logreg+sigmoid", {
            "encoder_version_id": enc_id, "C": 0.5, "class_weight": None, "calibration": "sigmoid", "ensemble": 5,
            "split": "by session", "classes": list(final.classes_)}, metrics)
        bio = io.BytesIO()
        pickle.dump({"model": final, "ensemble": ensemble, "encoder_version_id": enc_id}, bio)
        mv.artifact_key = storage().put_bytes(f"projects/{project_id}/models/context_head_{mv.id}.pkl", bio.getvalue())
        mv_id = mv.id
    n = predict_all(project_id, mv_id)
    metrics["model_version_id"] = mv_id
    metrics["predicted_calls"] = n
    publish(project_id, "retrain", **{k: v for k, v in metrics.items() if isinstance(v, (int, float, str))})
    return metrics


def _load_head(s, mv_id):
    mv = s.get(ModelVersion, mv_id)
    with open(storage().local_path(mv.artifact_key), "rb") as f:
        return pickle.load(f)


def _fit_ensemble(X, y, classes, seed, k=5):
    """Bootstrap heads (uncalibrated, fast) used only to measure epistemic uncertainty."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(seed + 101)
    heads = []
    for _ in range(k):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) < 2:
            continue
        heads.append(make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)).fit(X[idx], y[idx]))
    return {"heads": heads, "classes": classes}


def _bald(ens, X):
    if not ens or not ens["heads"]:
        return np.zeros(len(X))
    classes = ens["classes"]
    P = []
    for h in ens["heads"]:
        p = np.zeros((len(X), len(classes)))
        p[:, [classes.index(c) for c in h.classes_]] = h.predict_proba(X)
        P.append(p)
    P = np.array(P)
    H = lambda q: -(q * np.log(np.clip(q, 1e-12, 1))).sum(-1)  # noqa: E731
    return H(P.mean(0)) - H(P).mean(0)


def _write_predictions(project_id, mv_id, call_ids, X, model, ensemble=None):
    if not call_ids:
        return 0
    pr = model.predict_proba(X)
    classes = list(model.classes_)
    ent = -(pr * np.log(np.clip(pr, 1e-12, 1))).sum(1)
    epi = _bald(ensemble, X)
    with session_scope() as s:
        s.execute(delete(Prediction).where(Prediction.model_version_id == mv_id,
                                           Prediction.call_id.in_(call_ids)))
        s.bulk_insert_mappings(Prediction, [
            {"call_id": cid, "model_version_id": mv_id,
             "probs": {classes[j]: round(float(pr[i, j]), 4) for j in range(len(classes))},
             "top_context": classes[int(pr[i].argmax())], "top_prob": float(pr[i].max()), "entropy": float(ent[i]),
             "epistemic": float(epi[i])}
            for i, cid in enumerate(call_ids)])
    return len(call_ids)


def predict_all(project_id, mv_id) -> int:
    with session_scope() as s:
        st = _load_head(s, mv_id)
        call_ids, X = load_embeddings(s, project_id, st["encoder_version_id"])
    return _write_predictions(project_id, mv_id, call_ids, X, st["model"], st.get("ensemble"))


def predict_video(project_id: int, video_id: int) -> int | None:
    with session_scope() as s:
        mv = versions.latest(s, project_id, "context_head")
        if not mv:
            return None
        st = _load_head(s, mv.id)
        ids = s.scalars(select(Call.id).where(Call.video_id == video_id)).all()
        call_ids, X = load_embeddings(s, project_id, st["encoder_version_id"], ids)
        mv_id = mv.id
    return _write_predictions(project_id, mv_id, call_ids, X, st["model"], st.get("ensemble"))


def job_retrain(ctx, project_id: int):
    m = retrain(project_id)
    if m.get("status") != "ok" or "model_version_id" not in m:
        ctx.progress(1.0, reason=m.get("status"))
        return "skipped"
    ctx.progress(1.0, model_version=m["model_version_id"], labeled=m["n_labeled"],
                 **({"heldout_accuracy": round(m["heldout_accuracy"], 3)} if "heldout_accuracy" in m else {}))


def maybe_trigger_retrain(project_id: int):
    """Retrain after every N new human labels (N = project param retrain_every)."""
    from .jobs import enqueue
    from .pipeline import _global_pending

    with session_scope() as s:
        proj = s.get(Project, project_id)
        every = proj.param("retrain_every", DEFAULTS["retrain_every"])
        last = versions.latest(s, project_id, "context_head")
        since = s.scalar(select(func.count()).select_from(ContextLabel).where(
            ContextLabel.project_id == project_id, ContextLabel.source == "human",
            *( [ContextLabel.created_at > last.created_at] if last else [])))
    if since >= every and has_enough_labels(project_id) and not _global_pending(project_id, "retrain"):
        enqueue(project_id, None, "retrain", "vocal_atlas.learning.job_retrain", project_id)
        return True
    return False


def learning_curve(project_id: int) -> list[dict]:
    with session_scope() as s:
        rows = s.scalars(select(ModelVersion).where(ModelVersion.project_id == project_id,
                                                    ModelVersion.kind == "context_head")
                         .order_by(ModelVersion.id)).all()
        return [{"version": r.version, "id": r.id, "created_at": r.created_at, **(r.metrics or {})} for r in rows]


# ------------------------------------------------------------------ active learning
def label_queue(project_id: int, n: int = 12, strategy: str = "uncertainty", seed: int | None = None,
                exclude: set | None = None, pool: str = "all") -> list[int]:
    """Call ids to label next. 'uncertainty' (default) = highest predictive
    entropy, round-robin across call types; 'balanced' = see _balanced; 'random' for comparison."""
    rng = np.random.default_rng(seed)
    labeled = set(call_contexts(project_id).keys()) | (exclude or set())
    with session_scope() as s:
        mv = versions.latest(s, project_id, "context_head")
        rows = s.execute(select(Call.id, Call.cluster_label, Call.confidence).where(
            Call.project_id == project_id, Call.low_confidence.is_(False))).all()
        ent, epi = {}, {}
        if mv:
            for cid, e, b in s.execute(select(Prediction.call_id, Prediction.entropy, Prediction.epistemic).where(
                    Prediction.model_version_id == mv.id)).all():
                ent[cid], epi[cid] = e, b or 0.0
    if pool == "train":  # keep held-out sessions out of the queue (they are the yardstick)
        with session_scope() as s:
            held = heldout_videos(s, s.get(Project, project_id))
            in_held = set(s.scalars(select(Call.id).where(Call.video_id.in_(held))).all()) if held else set()
        rows = [r for r in rows if r.id not in in_held]
    cands = [r for r in rows if r.id not in labeled]
    if not cands:
        return []
    if strategy == "random":
        idx = rng.choice(len(cands), min(n, len(cands)), replace=False)
        return [cands[i].id for i in idx]
    if strategy == "balanced":
        return _balanced(rows, cands, labeled, epi, n, rng)
    # "uncertainty": highest entropy first, round-robin across call types
    by_type = {}
    if ent:
        for r in sorted(cands, key=lambda r: -ent.get(r.id, 0)):
            by_type.setdefault(r.cluster_label, []).append(r.id)
        order = sorted(by_type, key=lambda t: -ent.get(by_type[t][0], 0))
    else:
        lab_counts = Counter(r.cluster_label for r in rows if r.id in labeled)
        for r in sorted(cands, key=lambda r: (-r.confidence, rng.random())):
            by_type.setdefault(r.cluster_label, []).append(r.id)
        order = sorted(by_type, key=lambda t: lab_counts.get(t, 0))
    out = []
    while len(out) < n and any(by_type.values()):
        for t in order:
            if by_type[t] and len(out) < n:
                out.append(by_type[t].pop(0))
    return out


def _balanced(rows, cands, labeled, ent, n, rng):
    """Frequency- and disagreement-weighted allocation across call types (default).

    `ent` here is epistemic uncertainty (bootstrap-ensemble disagreement), not raw entropy. Each call
    type gets a share of the labeling budget proportional to how common it is times how much the
    ensemble disagrees about it, minus the labels it already has; within a type, calls come from the
    more disputed half at random. Pure entropy sampling keeps choosing calls that are ambiguous by
    nature (a call type used in several contexts), which teaches the model little."""
    count = Counter(r.cluster_label for r in rows)
    have = Counter(r.cluster_label for r in rows if r.id in labeled)
    by_type = {}
    for r in cands:
        by_type.setdefault(r.cluster_label, []).append(r.id)
    mean_ent = {t: float(np.mean([ent.get(i, 0.0) for i in ids])) if ent else 1.0 for t, ids in by_type.items()}
    w = {t: count[t] * (mean_ent[t] + 0.25) for t in by_type}
    W = sum(w.values()) or 1.0
    total = sum(have.values()) + n
    deficit = {t: w[t] / W * total - have[t] for t in by_type}
    for t, ids in by_type.items():
        if ent:
            ids.sort(key=lambda i: -ent.get(i, 0.0))
            top = ids[: max(1, len(ids) // 2)]
            rng.shuffle(top)
            by_type[t] = top + ids[len(top):]
        else:
            rng.shuffle(ids)
    out = []
    while len(out) < n and any(by_type.values()):
        t = max((t for t in by_type if by_type[t]), key=lambda t: deficit[t])
        out.append(by_type[t].pop(0))
        deficit[t] -= 1
    return out


# ------------------------------------------------------------------ translator
def translate_video(project_id: int, video_id: int) -> dict:
    from .context import heatmap

    hm = heatmap(project_id)
    cell = {(c["call_type"], c["context"]): c for c in hm["cells"]}
    with session_scope() as s:
        mv = versions.latest(s, project_id, "context_head")
        run = current_run(s, project_id)
        names = {}
        if run:
            names = {c.label: c.name or f"Type {c.label + 1}"
                     for c in s.scalars(select(Cluster).where(Cluster.run_id == run.id)).all()}
        calls = s.scalars(select(Call).where(Call.video_id == video_id).order_by(Call.onset_s)).all()
        preds = {}
        if mv:
            preds = {p.call_id: p for p in s.scalars(select(Prediction).where(
                Prediction.model_version_id == mv.id, Prediction.call_id.in_([c.id for c in calls]))).all()}
        labeled = call_contexts(project_id)
        enc_id = mv.params.get("encoder_version_id") if mv else None
        timeline = []
        for c in calls:
            item = {"call_id": c.id, "onset_s": c.onset_s, "offset_s": c.offset_s, "confidence": c.confidence,
                    "low_confidence": c.low_confidence, "call_type": c.cluster_label,
                    "call_type_name": names.get(c.cluster_label, "unassigned") if c.cluster_label >= 0 else "unassigned",
                    "individual": c.individual, "top_contexts": [], "references": [], "statement": None}
            p = preds.get(c.id)
            if p:
                top = sorted(p.probs.items(), key=lambda kv: -kv[1])[:3]
                for k, prob in top:
                    ev = cell.get((c.cluster_label, k))
                    item["top_contexts"].append({
                        "context": k, "probability": prob,
                        "type_rate": ev["p_context_given_type"] if ev else None,
                        "type_rate_ci": ev["p_ci"] if ev else None, "n": ev["n"] if ev else 0,
                        "significant": ev["significant"] if ev else False})
                k0, p0 = top[0]
                ev = cell.get((c.cluster_label, k0))
                n_type = next((t["n_labeled"] for t in hm["call_types"] if t["label"] == c.cluster_label), 0)
                ci = (f", CI {ev['p_ci'][0] * 100:.0f}–{ev['p_ci'][1] * 100:.0f}%"
                      if ev and ev["p_ci"][0] is not None else "")
                item["statement"] = (f"{item['call_type_name']} · predicts {k0} ({p0 * 100:.0f}%{ci}) · "
                                     f"{n_type} labeled examples of this type")
            if enc_id:
                q = s.scalars(select(Embedding.vector).where(Embedding.call_id == c.id,
                                                             Embedding.model_version_id == enc_id)).first()
                if q is not None and labeled:
                    near = s.execute(
                        select(Embedding.call_id, Embedding.vector.l2_distance(q).label("d"))
                        .join(Call, Call.id == Embedding.call_id)
                        .where(Embedding.model_version_id == enc_id, Call.project_id == project_id,
                               Call.id != c.id, Call.id.in_(list(labeled.keys())))
                        .order_by("d").limit(3)).all()
                    item["references"] = [{"call_id": r.call_id, "distance": round(float(r.d), 3),
                                           "context": labeled[r.call_id]["primary"]} for r in near]
            timeline.append(item)
    return {"video_id": video_id, "model_version": mv.version if mv else None, "calls": timeline,
            "note": "Predictions describe what each call type co-occurs with in labeled footage. "
                    "They are not translations of meaning."}
