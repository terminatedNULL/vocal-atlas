"""Repertoire discovery: UMAP + HDBSCAN on call embeddings, bootstrap stability, confound report,
and incremental assignment of new calls to the existing clusters between scheduled re-clusters."""
import io
import pickle
from collections import Counter

import numpy as np
from sqlalchemy import select, update

from . import versions
from .db import session_scope
from .events import publish
from .models import Call, Cluster, ClusteringRun, ClusterMembership, Embedding, Project, Video
from .storage import storage

MIN_CALLS = 30
DEFAULTS = {
    "umap_neighbors": 15,
    "umap_cluster_dims": 10,
    "hdbscan_min_cluster_frac": 0.02,
    "hdbscan_min_cluster_cap": 60,
    "hdbscan_min_cluster_size": 8,
    "hdbscan_min_samples": 5,
    "bootstrap_runs": 8,
    "bootstrap_frac": 0.8,
    "assign_radius_mult": 1.25,
    "seed": 42,
}


def load_embeddings(s, project_id, encoder_mv_id, call_ids=None):
    q = (select(Embedding.call_id, Embedding.vector).join(Call, Call.id == Embedding.call_id)
         .where(Call.project_id == project_id, Embedding.model_version_id == encoder_mv_id))
    if call_ids is not None:
        q = q.where(Embedding.call_id.in_(call_ids))
    rows = s.execute(q.order_by(Embedding.call_id)).all()
    if not rows:
        return [], np.zeros((0, 0), np.float32)
    return [r[0] for r in rows], np.stack([np.asarray(r[1], np.float32) for r in rows])


def _jaccard_stability(Z, labels, p, rng):
    import hdbscan

    clusters = [c for c in sorted(set(labels)) if c >= 0]
    scores = {c: [] for c in clusters}
    n = len(Z)
    for _ in range(p["bootstrap_runs"]):
        idx = rng.choice(n, int(n * p["bootstrap_frac"]), replace=False)
        bl = hdbscan.HDBSCAN(min_cluster_size=_mcs(len(idx), p), min_samples=p["hdbscan_min_samples"]).fit_predict(Z[idx])
        for c in clusters:
            orig = set(np.where(labels[idx] == c)[0])
            if not orig:
                continue
            best = 0.0
            for b in set(bl[list(orig)]):
                if b < 0:
                    continue
                other = set(np.where(bl == b)[0])
                best = max(best, len(orig & other) / len(orig | other))
            scores[c].append(best)
    return {c: float(np.mean(v)) if v else 0.0 for c, v in scores.items()}


def _mcs(n, p):
    # grows with data but is capped, so rare call types can still form their own cluster
    return max(p["hdbscan_min_cluster_size"], min(p["hdbscan_min_cluster_cap"], int(n * p["hdbscan_min_cluster_frac"])))


def _confounds(calls_meta, members) -> list[str]:
    """Flag clusters whose calls come mostly from one session, camera, location or day while the
    project as a whole does not."""
    flags = []
    for field, label in (("video_id", "recording"), ("camera", "camera"), ("location", "location"),
                         ("day", "day")):
        vals = [calls_meta[i][field] for i in members if calls_meta[i][field] is not None]
        allvals = [m[field] for m in calls_meta if m[field] is not None]
        if len(vals) < 10 or len(set(allvals)) < 2:
            continue
        top, cnt = Counter(vals).most_common(1)[0]
        share = cnt / len(vals)
        base = Counter(allvals)[top] / len(allvals)
        if share >= 0.8 and base < 0.6:
            flags.append(f"{int(share * 100)}% of calls come from one {label} ({top}); project-wide that "
                         f"{label} has {int(base * 100)}%.")
    return flags


def recluster(project_id: int, progress=None) -> dict:
    import hdbscan
    import umap
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score
    from sklearn.preprocessing import StandardScaler

    from .pipeline import encoder_version

    with session_scope() as s:
        proj = s.get(Project, project_id)
        p = {**DEFAULTS, **{k: proj.param(k, v) for k, v in DEFAULTS.items()}}
        _, enc_mv = encoder_version(s, proj)
        enc_mv_id = enc_mv.id
        call_ids, X = load_embeddings(s, project_id, enc_mv_id)
        if len(call_ids) < MIN_CALLS:
            return {"skipped": f"need at least {MIN_CALLS} embedded calls, have {len(call_ids)}"}
        meta_rows = s.execute(
            select(Call.id, Call.video_id, Call.true_type, Video.meta).join(Video, Video.id == Call.video_id)
            .where(Call.id.in_(call_ids)).order_by(Call.id)).all()
    meta = {r.id: r for r in meta_rows}
    calls_meta = [{"video_id": meta[c].video_id, "camera": (meta[c].meta or {}).get("camera"),
                   "location": (meta[c].meta or {}).get("location"),
                   "day": (meta[c].meta or {}).get("recorded_at"), "true": meta[c].true_type} for c in call_ids]
    rng = np.random.default_rng(p["seed"])
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    pca = None
    if Xs.shape[1] > 50 and Xs.shape[0] > 60:
        pca = PCA(n_components=50, random_state=p["seed"]).fit(Xs)
        Xs = pca.transform(Xs)
    if progress:
        progress(0.15)
    nn = min(p["umap_neighbors"], len(Xs) - 1)
    u10 = umap.UMAP(n_components=min(p["umap_cluster_dims"], Xs.shape[1]), n_neighbors=nn, min_dist=0.0,
                    random_state=p["seed"]).fit(Xs)
    Z = u10.embedding_
    if progress:
        progress(0.45)
    u2 = umap.UMAP(n_components=2, n_neighbors=nn, min_dist=0.15, random_state=p["seed"]).fit(Xs)
    M = u2.embedding_
    if progress:
        progress(0.7)
    clusterer = hdbscan.HDBSCAN(min_cluster_size=_mcs(len(Z), p), min_samples=p["hdbscan_min_samples"],
                                prediction_data=True)
    labels = clusterer.fit_predict(Z)
    probs = clusterer.probabilities_
    stability = _jaccard_stability(Z, labels, p, rng)
    if progress:
        progress(0.85)
    clusters = []
    for c in sorted(set(labels)):
        if c < 0:
            continue
        idx = np.where(labels == c)[0]
        cent = Z[idx].mean(0)
        d = np.linalg.norm(Z[idx] - cent, axis=1)
        medoid = idx[int(np.argmin(d))]
        clusters.append({"label": int(c), "idx": idx, "centroid": cent, "radius": float(np.percentile(d, 95)),
                         "medoid_call": call_ids[medoid], "stability": stability.get(c, 0.0),
                         "confounds": _confounds(calls_meta, idx)})
    metrics = {"n_calls": len(call_ids), "n_clusters": len(clusters),
               "noise_frac": float((labels < 0).mean()),
               "mean_stability": float(np.mean([c["stability"] for c in clusters])) if clusters else 0.0}
    truth = [m["true"] for m in calls_meta]
    has_truth = [i for i, t in enumerate(truth) if t]
    if len(has_truth) >= 20:
        t = [truth[i] for i in has_truth]
        lab = labels[has_truth]
        metrics["ari_all"] = float(adjusted_rand_score(t, lab))
        nz = [k for k, i in enumerate(has_truth) if labels[i] >= 0]
        if nz:
            metrics["ari_non_noise"] = float(adjusted_rand_score([t[k] for k in nz], lab[nz]))
        metrics["n_truth"] = len(has_truth)
    state = {"scaler": scaler, "pca": pca, "u10": u10, "u2": u2,
             "centroids": {c["label"]: c["centroid"] for c in clusters},
             "radius": {c["label"]: c["radius"] for c in clusters}, "params": p}
    bio = io.BytesIO()
    pickle.dump(state, bio)
    with session_scope() as s:
        mv = versions.new(s, project_id, "clustering", "umap+hdbscan", {**p, "encoder_version_id": enc_mv_id},
                          metrics)
        key = f"projects/{project_id}/models/clustering_{mv.id}.pkl"
        storage().put_bytes(key, bio.getvalue())
        mv.artifact_key = key
        s.execute(update(ClusteringRun).where(ClusteringRun.project_id == project_id).values(is_current=False))
        run = ClusteringRun(project_id=project_id, model_version_id=mv.id, encoder_version_id=enc_mv_id,
                            n_calls=len(call_ids), metrics=metrics, is_current=True)
        s.add(run)
        s.flush()
        for c in clusters:
            s.add(Cluster(run_id=run.id, label=c["label"], size=len(c["idx"]), stability=c["stability"],
                          medoid_call_id=c["medoid_call"], centroid=c["centroid"].tolist(),
                          name=f"Type {c['label'] + 1}", confounds=c["confounds"]))
        s.bulk_insert_mappings(ClusterMembership, [
            {"run_id": run.id, "call_id": cid, "label": int(labels[i]), "probability": float(probs[i])}
            for i, cid in enumerate(call_ids)])
        s.bulk_update_mappings(Call, [
            {"id": cid, "cluster_label": int(labels[i]), "map_x": float(M[i, 0]), "map_y": float(M[i, 1])}
            for i, cid in enumerate(call_ids)])
        run_id = run.id
    publish(project_id, "recluster", run_id=run_id, **metrics)
    return {"run_id": run_id, **metrics}


def _load_state(s, run_id):
    run = s.get(ClusteringRun, run_id)
    from .models import ModelVersion

    mv = s.get(ModelVersion, run.model_version_id)
    with open(storage().local_path(mv.artifact_key), "rb") as f:
        return run, pickle.load(f)


def assign_incremental(run_id: int, video_id: int) -> dict:
    """Place a new video's calls on the existing map and in the nearest existing cluster (if close
    enough). Old videos are untouched; the next scheduled re-cluster refits everything."""
    with session_scope() as s:
        run, st = _load_state(s, run_id)
        ids = s.scalars(select(Call.id).where(Call.video_id == video_id)).all()
        call_ids, X = load_embeddings(s, run.project_id, run.encoder_version_id, ids)
        project_id = run.project_id
    if not call_ids:
        return {"assigned": 0, "unassigned": 0}
    Xs = st["scaler"].transform(X)
    if st["pca"] is not None:
        Xs = st["pca"].transform(Xs)
    Z = st["u10"].transform(Xs)
    M = st["u2"].transform(Xs)
    labels, probs = [], []
    cents = st["centroids"]
    mult = st["params"]["assign_radius_mult"]
    for z in Z:
        best, bd = -1, np.inf
        for c, cent in cents.items():
            d = float(np.linalg.norm(z - cent))
            if d < bd:
                best, bd = c, d
        if best >= 0 and bd <= st["radius"][best] * mult:
            labels.append(best)
            probs.append(float(np.exp(-bd / max(1e-6, st["radius"][best]))))
        else:
            labels.append(-1)
            probs.append(0.0)
    with session_scope() as s:
        s.query(ClusterMembership).filter(ClusterMembership.run_id == run_id,
                                          ClusterMembership.call_id.in_(call_ids)).delete()
        s.bulk_insert_mappings(ClusterMembership, [
            {"run_id": run_id, "call_id": cid, "label": labels[i], "probability": probs[i], "incremental": True}
            for i, cid in enumerate(call_ids)])
        s.bulk_update_mappings(Call, [
            {"id": cid, "cluster_label": labels[i], "map_x": float(M[i, 0]), "map_y": float(M[i, 1])}
            for i, cid in enumerate(call_ids)])
    n_ok = sum(1 for x in labels if x >= 0)
    publish(project_id, "calls_assigned", video_id=video_id, n=len(call_ids))
    return {"assigned": n_ok, "unassigned": len(labels) - n_ok}


def job_recluster(ctx, project_id: int):
    r = recluster(project_id, progress=ctx.progress)
    if "skipped" in r:
        ctx.progress(1.0, reason=r["skipped"])
        return "skipped"
    ctx.progress(1.0, clusters=r["n_clusters"], calls=r["n_calls"],
                 **({"ari": round(r["ari_all"], 3)} if "ari_all" in r else {}))
    # Downstream global steps depend on cluster labels.
    from .jobs import enqueue

    enqueue(project_id, None, "sequences", "vocal_atlas.sequences.job_sequences", project_id)
    from .learning import has_enough_labels

    if has_enough_labels(project_id):
        enqueue(project_id, None, "retrain", "vocal_atlas.learning.job_retrain", project_id)


def current_run(s, project_id):
    return s.scalars(select(ClusteringRun).where(ClusteringRun.project_id == project_id,
                                                 ClusteringRun.is_current.is_(True))
                     .order_by(ClusteringRun.id.desc())).first()
