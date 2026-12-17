"""Context linking and the "context dictionary".

A call's context = the labels that overlap a window around it ([onset - pre, offset + post]).
Labels tied to one call (call_id set, e.g. from the labeling queue) apply to that call only.
Labels starting shortly *after* the call are logged separately as receiver responses.

The heatmap reports, per call type x context: P(context | call type), lift, PMI, session-level
bootstrap confidence intervals, and a shuffled-label baseline with BH-corrected p-values.
Wording is always "co-occurs with" / "predicts", never "means".
"""
from collections import Counter, defaultdict

import numpy as np
from sqlalchemy import or_, select

from .db import session_scope
from .models import Call, Cluster, ContextLabel, Project
from .clustering import current_run

DEFAULTS = {"ctx_pre_s": 2.0, "ctx_post_s": 2.0, "response_window_s": 3.0, "ctx_bootstrap": 200,
            "ctx_permutations": 200}


def _label_ok(lab: ContextLabel, sources) -> bool:
    if lab.source not in sources:
        return False
    if lab.source != "human" and lab.accepted is False:
        return False
    return True


def call_contexts(project_id: int, sources=("human",), call_ids=None):
    """Returns {call_id: {"video": vid, "cluster": c, "contexts": set, "primary": str|None,
    "responses": set, "labelers": {labeler: primary}}} for calls with at least one label."""
    with session_scope() as s:
        proj = s.get(Project, project_id)
        p = {k: proj.param(k, v) for k, v in DEFAULTS.items()}
        q = select(Call.id, Call.video_id, Call.onset_s, Call.offset_s, Call.cluster_label).where(
            Call.project_id == project_id)
        if call_ids is not None:
            q = q.where(Call.id.in_(call_ids))
        calls = s.execute(q.order_by(Call.video_id, Call.onset_s)).all()
        labels = s.scalars(select(ContextLabel).where(ContextLabel.project_id == project_id)).all()
        labels = [lab for lab in labels if _label_ok(lab, sources)]
    by_video = defaultdict(list)
    by_call = defaultdict(list)
    for lab in labels:
        (by_call[lab.call_id] if lab.call_id else by_video[lab.video_id]).append(lab)
    out = {}
    for c in calls:
        w0, w1 = c.onset_s - p["ctx_pre_s"], c.offset_s + p["ctx_post_s"]
        ctxs, resp, labelers = set(), set(), {}
        best, best_ov = None, -1.0
        cands = by_call.get(c.id, []) or [lab for lab in by_video.get(c.video_id, [])
                                          if lab.end_s > w0 and lab.start_s < c.offset_s + p["response_window_s"]]
        for lab in cands:
            if lab.call_id or (lab.end_s > w0 and lab.start_s < w1):
                if lab.call_id is None and lab.start_s > c.offset_s:
                    resp.add(lab.label)  # began after the call: a response, not the call's context
                    continue
                ctxs.add(lab.label)
                ov = min(lab.end_s, c.offset_s) - max(lab.start_s, c.onset_s) + (100 if lab.call_id else 0)
                if lab.source == "human":
                    ov += 50
                if ov > best_ov:
                    best, best_ov = lab.label, ov
                if lab.source == "human" and lab.labeler:
                    labelers.setdefault(lab.labeler, lab.label)
            elif lab.start_s > c.offset_s:
                resp.add(lab.label)
        if ctxs:
            out[c.id] = {"video": c.video_id, "cluster": c.cluster_label, "contexts": ctxs, "primary": best,
                         "responses": resp, "labelers": labelers}
    return out


def _bh(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    q = p[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1)
    return out


def _kappa(pairs):
    """Cohen's kappa for a list of (label_a, label_b)."""
    if not pairs:
        return None
    cats = sorted({x for p in pairs for x in p})
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in cats) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def heatmap(project_id: int, sources=("human",), seed: int = 0, shuffle_seed: int | None = None) -> dict:
    """shuffle_seed: permute which labeled call got which context set (a negative control)."""
    with session_scope() as s:
        proj = s.get(Project, project_id)
        p = {k: proj.param(k, v) for k, v in DEFAULTS.items()}
        contexts_vocab = list(proj.contexts or [])
        run = current_run(s, project_id)
        clusters = {}
        if run:
            for c in s.scalars(select(Cluster).where(Cluster.run_id == run.id)).all():
                clusters[c.label] = {"name": c.name or f"Type {c.label + 1}", "size": c.size,
                                     "stability": c.stability, "confounds": c.confounds}
    cc = call_contexts(project_id, sources)
    rows = [(cid, v) for cid, v in cc.items() if v["cluster"] >= 0]
    if shuffle_seed is not None:
        prng = np.random.default_rng(shuffle_seed)
        perm = prng.permutation(len(rows))
        rows = [(cid, {**v, "contexts": rows[perm[i]][1]["contexts"], "primary": rows[perm[i]][1]["primary"],
                       "responses": rows[perm[i]][1]["responses"]}) for i, (cid, v) in enumerate(rows)]
    ctx_list = [k for k in contexts_vocab if any(k in v["contexts"] for _, v in rows)]
    extra = sorted({k for _, v in rows for k in v["contexts"]} - set(ctx_list))
    ctx_list += extra
    types = sorted({v["cluster"] for _, v in rows})
    result = {"contexts": ctx_list, "call_types": [], "cells": [], "n_labeled_calls": len(rows),
              "sources": list(sources), "n_sessions": len({v["video"] for _, v in rows}),
              "window": {"pre_s": p["ctx_pre_s"], "post_s": p["ctx_post_s"]}}
    if not rows or not ctx_list:
        result["agreement"] = _agreement(cc)
        return result
    N, K, T = len(rows), len(ctx_list), len(types)
    tix = {t: i for i, t in enumerate(types)}
    kix = {k: i for i, k in enumerate(ctx_list)}
    A = np.zeros((N, K), bool)  # call x context indicator
    tvec = np.zeros(N, int)
    sess = np.zeros(N, int)
    vids = {}
    for r, (_, v) in enumerate(rows):
        tvec[r] = tix[v["cluster"]]
        sess[r] = vids.setdefault(v["video"], len(vids))
        for k in v["contexts"]:
            A[r, kix[k]] = True
        # (responses reported separately below)
    resp = np.zeros((N, K), bool)
    for r, (_, v) in enumerate(rows):
        for k in v["responses"]:
            if k in kix:
                resp[r, kix[k]] = True

    def stats(A_, t_):
        onehot = np.zeros((len(t_), T))
        onehot[np.arange(len(t_)), t_] = 1
        n_t = onehot.sum(0)  # T
        n_tk = onehot.T @ A_.astype(float)  # T x K
        pk = A_.mean(0)  # K
        with np.errstate(divide="ignore", invalid="ignore"):
            p_k_t = n_tk / n_t[:, None]
            lift = p_k_t / pk[None, :]
        return n_t, n_tk, p_k_t, lift

    n_t, n_tk, p_k_t, lift = stats(A, tvec)
    rng = np.random.default_rng(seed)
    # session-level bootstrap
    S = len(vids)
    sess_rows = [np.where(sess == i)[0] for i in range(S)]
    boot_p, boot_l = [], []
    for _ in range(p["ctx_bootstrap"]):
        pick = rng.integers(0, S, S)
        idx = np.concatenate([sess_rows[i] for i in pick])
        _, _, bp, bl = stats(A[idx], tvec[idx])
        boot_p.append(bp)
        boot_l.append(bl)
    boot_p, boot_l = np.array(boot_p), np.array(boot_l)
    with np.errstate(invalid="ignore"):
        p_lo, p_hi = np.nanpercentile(boot_p, 2.5, axis=0), np.nanpercentile(boot_p, 97.5, axis=0)
        l_lo, l_hi = np.nanpercentile(boot_l, 2.5, axis=0), np.nanpercentile(boot_l, 97.5, axis=0)
    # shuffled-label baseline: permute context rows across calls
    null_ge = np.zeros((T, K))
    null_mean = np.zeros((T, K))
    for _ in range(p["ctx_permutations"]):
        perm = rng.permutation(N)
        _, _, _, nl = stats(A[perm], tvec)
        nl = np.nan_to_num(nl)
        null_ge += nl >= np.nan_to_num(lift) - 1e-12
        null_mean += nl
    pval = (null_ge + 1) / (p["ctx_permutations"] + 1)
    null_mean /= p["ctx_permutations"]
    qval = _bh(pval.ravel()).reshape(T, K)
    # mutual information between call type and primary context
    prim = [v["primary"] for _, v in rows]
    mi = _mi(tvec, [kix.get(x, -1) for x in prim])
    mi_null = np.mean([_mi(tvec, rng.permutation([kix.get(x, -1) for x in prim])) for _ in range(50)])
    resp_rate = (np.eye(T)[tvec].T @ resp.astype(float)) / np.maximum(1, n_t)[:, None]
    for ti, t in enumerate(types):
        info = clusters.get(t, {"name": f"Type {t + 1}", "size": None, "stability": None, "confounds": []})
        n = int(n_t[ti])
        result["call_types"].append({
            "label": int(t), "name": info["name"], "n_labeled": n, "size": info["size"],
            "stability": info["stability"], "confounds": info["confounds"],
            "sufficiency": "insufficient" if n < 10 else ("low" if n < 30 else "ok")})
        for ki, k in enumerate(ctx_list):
            sig = bool(qval[ti, ki] < 0.05 and lift[ti, ki] > 1 and l_lo[ti, ki] > 1)
            result["cells"].append({
                "call_type": int(t), "context": k, "n": int(n_tk[ti, ki]),
                "p_context_given_type": _f(p_k_t[ti, ki]), "p_ci": [_f(p_lo[ti, ki]), _f(p_hi[ti, ki])],
                "lift": _f(lift[ti, ki]), "lift_ci": [_f(l_lo[ti, ki]), _f(l_hi[ti, ki])],
                "pmi": _f(np.log2(lift[ti, ki])) if lift[ti, ki] > 0 else None,
                "baseline_lift": _f(null_mean[ti, ki]), "p_value": _f(pval[ti, ki]), "q_value": _f(qval[ti, ki]),
                "significant": sig, "response_rate": _f(resp_rate[ti, ki]),
                "evidence": (f"{info['name']} co-occurs with {k} in {p_k_t[ti, ki] * 100:.0f}% of labeled cases "
                             f"(CI {p_lo[ti, ki] * 100:.0f}–{p_hi[ti, ki] * 100:.0f}%, n={n}); "
                             f"lift {lift[ti, ki]:.2f} vs shuffled {null_mean[ti, ki]:.2f}")})
    result["mutual_information_bits"] = mi
    result["mutual_information_shuffled_bits"] = float(mi_null)
    result["agreement"] = _agreement(cc)
    return result


def _agreement(cc):
    pairs = []
    for v in cc.values():
        labs = list(v["labelers"].values())
        for i in range(len(labs)):
            for j in range(i + 1, len(labs)):
                pairs.append((labs[i], labs[j]))
    k = _kappa(pairs)
    return {"n_double_labeled": len(pairs), "cohens_kappa": None if k is None else round(k, 3)}


def _mi(a, b):
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    if n == 0:
        return 0.0
    joint = Counter(zip(a.tolist(), b.tolist()))
    pa, pb = Counter(a.tolist()), Counter(b.tolist())
    return float(sum(c / n * np.log2((c / n) / (pa[x] / n * pb[y] / n)) for (x, y), c in joint.items()))


def _f(x):
    if x is None or not np.isfinite(x):
        return None
    return round(float(x), 4)


def labeled_call_ids(project_id: int, sources=("human",)) -> set[int]:
    return set(call_contexts(project_id, sources).keys())


def human_label_count(project_id: int) -> int:
    with session_scope() as s:
        return len(s.scalars(select(ContextLabel.id).where(ContextLabel.project_id == project_id,
                                                           or_(ContextLabel.source == "human",
                                                               ContextLabel.accepted.is_(True)))).all())
