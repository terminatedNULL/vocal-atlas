"""Sequence ("grammar") analysis over call-type tokens.

Recordings become bouts of call-type tokens (split at gaps > bout_gap_s). We report transition
probabilities, edges and n-gram motifs enriched relative to within-bout shuffles, inter-call intervals,
and a small interpolated trigram next-token model whose held-out perplexity is compared with the same
model trained on shuffled bouts (order destroyed, composition kept).
"""
import json
from collections import Counter, defaultdict

import numpy as np
from sqlalchemy import select

from . import versions
from .clustering import current_run
from .db import session_scope
from .events import publish
from .learning import heldout_videos
from .models import Call, Cluster, Project
from .storage import storage

DEFAULTS = {"bout_gap_s": 1.0, "seq_permutations": 200, "motif_min_count": 5}
BOS, EOS = "<s>", "</s>"


def bouts(project_id: int):
    with session_scope() as s:
        proj = s.get(Project, project_id)
        gap = proj.param("bout_gap_s", DEFAULTS["bout_gap_s"])
        rows = s.execute(select(Call.video_id, Call.onset_s, Call.offset_s, Call.cluster_label)
                         .where(Call.project_id == project_id, Call.cluster_label >= 0)
                         .order_by(Call.video_id, Call.onset_s)).all()
    out = defaultdict(list)  # video -> list of bouts [(token, onset, offset)]
    cur, last_v, last_off = [], None, None
    for r in rows:
        if r.video_id != last_v or (last_off is not None and r.onset_s - last_off > gap):
            if cur:
                out[last_v].append(cur)
            cur = []
        cur.append((int(r.cluster_label), r.onset_s, r.offset_s))
        last_v, last_off = r.video_id, r.offset_s
    if cur:
        out[last_v].append(cur)
    return out


class TrigramLM:
    def __init__(self, lambdas=(0.1, 0.3, 0.6), k=0.1):
        self.l1, self.l2, self.l3 = lambdas
        self.k = k

    def fit(self, seqs, vocab):
        self.V = list(vocab) + [EOS]
        self.u, self.b, self.t = Counter(), Counter(), Counter()
        self.bctx, self.tctx = Counter(), Counter()
        for seq in seqs:
            toks = [BOS, BOS] + list(seq) + [EOS]
            for i in range(2, len(toks)):
                w, p1, p2 = toks[i], toks[i - 1], toks[i - 2]
                self.u[w] += 1
                self.b[(p1, w)] += 1
                self.bctx[p1] += 1
                self.t[(p2, p1, w)] += 1
                self.tctx[(p2, p1)] += 1
        self.N = sum(self.u.values())
        return self

    def prob(self, p2, p1, w):
        V = len(self.V)
        pu = (self.u[w] + self.k) / (self.N + self.k * V)
        pb = (self.b[(p1, w)] + self.k) / (self.bctx[p1] + self.k * V)
        pt = (self.t[(p2, p1, w)] + self.k) / (self.tctx[(p2, p1)] + self.k * V)
        return self.l1 * pu + self.l2 * pb + self.l3 * pt

    def perplexity(self, seqs):
        ll, n = 0.0, 0
        for seq in seqs:
            toks = [BOS, BOS] + list(seq) + [EOS]
            for i in range(2, len(toks)):
                ll += np.log(self.prob(toks[i - 2], toks[i - 1], toks[i]))
                n += 1
        return float(np.exp(-ll / max(1, n)))


def _ngrams(seqs, n):
    c = Counter()
    for s in seqs:
        for i in range(len(s) - n + 1):
            c[tuple(s[i : i + n])] += 1
    return c


def analyse(project_id: int, seed: int = 0) -> dict:
    with session_scope() as s:
        proj = s.get(Project, project_id)
        p = {k: proj.param(k, v) for k, v in DEFAULTS.items()}
        held = heldout_videos(s, proj)
        run = current_run(s, project_id)
        names = {}
        if run:
            names = {c.label: c.name or f"Type {c.label + 1}"
                     for c in s.scalars(select(Cluster).where(Cluster.run_id == run.id)).all()}
    bv = bouts(project_id)
    all_bouts = [b for v in bv.values() for b in v]
    seqs = [[t for t, _, _ in b] for b in all_bouts]
    vocab = sorted({t for s_ in seqs for t in s_})
    rng = np.random.default_rng(seed)
    res = {"n_bouts": len(seqs), "n_tokens": sum(map(len, seqs)), "vocab": [
        {"label": t, "name": names.get(t, f"Type {t + 1}"), "count": sum(s_.count(t) for s_ in seqs)} for t in vocab],
        "bout_gap_s": p["bout_gap_s"]}
    if len(vocab) < 2 or res["n_tokens"] < 20:
        res["status"] = "not enough clustered calls"
        return res
    # transitions and inter-call intervals
    obs2 = _ngrams(seqs, 2)
    ici = defaultdict(list)
    for b in all_bouts:
        for (a, _, a_off), (c, c_on, _) in zip(b, b[1:]):
            ici[(a, c)].append(c_on - a_off)
    from_tot = Counter()
    for (a, _), n in obs2.items():
        from_tot[a] += n
    # within-bout shuffles
    null2, null3 = defaultdict(list), defaultdict(list)
    obs3 = _ngrams(seqs, 3)
    for _ in range(p["seq_permutations"]):
        sh = [list(rng.permutation(s_)) for s_ in seqs]
        c2, c3 = _ngrams(sh, 2), _ngrams(sh, 3)
        for k in obs2:
            null2[k].append(c2.get(k, 0))
        for k in obs3:
            null3[k].append(c3.get(k, 0))
    edges = []
    for (a, b), n in obs2.items():
        nl = np.array(null2[(a, b)])
        mu, sd = nl.mean(), nl.std() + 1e-9
        edges.append({"source": a, "target": b, "count": n, "p": n / from_tot[a], "expected": float(mu),
                      "z": float((n - mu) / sd), "p_value": float(((nl >= n).sum() + 1) / (len(nl) + 1)),
                      "median_ici_s": float(np.median(ici[(a, b)])) if ici[(a, b)] else None})
    edges.sort(key=lambda e: -e["count"])
    motifs = []
    for n_, obs, null in ((2, obs2, null2), (3, obs3, null3)):
        for k, c in obs.items():
            if c < p["motif_min_count"]:
                continue
            nl = np.array(null[k])
            mu = nl.mean()
            motifs.append({"tokens": list(k), "names": [names.get(t, f"Type {t + 1}") for t in k], "n": n_,
                           "count": c, "expected": float(mu), "enrichment": float(c / max(mu, 0.5)),
                           "p_value": float(((nl >= c).sum() + 1) / (len(nl) + 1))})
    motifs = sorted([m for m in motifs if m["enrichment"] > 1.2 and m["p_value"] < 0.05],
                    key=lambda m: -m["enrichment"])[:20]
    # next-token model: train on non-held-out sessions, evaluate on held-out sessions
    train = [[t for t, _, _ in b] for v, bb in bv.items() if v not in held for b in bb]
    test = [[t for t, _, _ in b] for v, bb in bv.items() if v in held for b in bb]
    lm = {}
    if train and test:
        m_real = TrigramLM().fit(train, vocab)
        ppl_real = m_real.perplexity(test)
        ppl_shuf = float(np.mean([TrigramLM().fit([list(rng.permutation(s_)) for s_ in train], vocab).perplexity(test)
                                  for _ in range(5)]))
        uni = TrigramLM(lambdas=(1.0, 0.0, 0.0)).fit(train, vocab).perplexity(test)
        lm = {"perplexity": ppl_real, "perplexity_shuffled_order": ppl_shuf, "perplexity_unigram": uni,
              "train_bouts": len(train), "test_bouts": len(test),
              "order_effect": "sequence order carries information" if ppl_real < ppl_shuf * 0.97 else
              "no evidence that order matters yet"}
    res.update({"status": "ok", "edges": edges, "motifs": motifs, "language_model": lm})
    return res


def job_sequences(ctx, project_id: int):
    r = analyse(project_id)
    if r.get("status") != "ok":
        ctx.progress(1.0, reason=r.get("status"))
        return "skipped"
    with session_scope() as s:
        run = current_run(s, project_id)
        mv = versions.new(s, project_id, "sequence", "trigram+shuffle", {
            "clustering_run_id": run.id if run else None, **DEFAULTS}, {
            k: v for k, v in r["language_model"].items() if isinstance(v, (int, float, str))} | {
            "n_bouts": r["n_bouts"], "n_motifs": len(r["motifs"])})
        mv.artifact_key = storage().put_bytes(f"projects/{project_id}/models/sequences_{mv.id}.json",
                                              json.dumps(r).encode())
    publish(project_id, "sequences", n_bouts=r["n_bouts"])
    ctx.progress(1.0, bouts=r["n_bouts"], motifs=len(r["motifs"]),
                 **({"perplexity": round(r["language_model"]["perplexity"], 2)} if r["language_model"] else {}))


def latest(project_id: int) -> dict | None:
    with session_scope() as s:
        mv = versions.latest(s, project_id, "sequence")
        if not mv or not mv.artifact_key:
            return None
        data = json.loads(storage().local_path(mv.artifact_key).read_text())
        data["model_version"] = mv.version
        data["created_at"] = str(mv.created_at)
        return data
