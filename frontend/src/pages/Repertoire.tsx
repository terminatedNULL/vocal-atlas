import { useState } from 'react'
import { useParams } from 'react-router-dom'
import { api, pct, typeColor, useLive } from '../api'
import { Empty, Meter, Spec, useOpenCall } from '../components'

export function Repertoire() {
  const { pid } = useParams()
  const { data, reload } = useLive<any>(`/api/projects/${pid}/repertoire`, pid, ['recluster', 'label', 'retrain'])
  const openCall = useOpenCall()
  const [open, setOpen] = useState<number | null>(null)
  const [examples, setExamples] = useState<number[]>([])
  if (!data) return <div className="page">Loading…</div>
  if (!data.run) return <div className="page"><h1>Repertoire</h1><Empty>No call types yet. They appear after the first clustering run.</Empty></div>
  const r = data.run
  const show = async (label: number) => {
    setOpen(label)
    setExamples(await api(`/api/clusters/${label}/examples?project_id=${pid}&n=18`))
  }
  return (
    <div className="page wide">
      <h1>Repertoire</h1>
      <p className="muted">{r.n_clusters} candidate call types from {r.n_calls.toLocaleString()} calls
        · mean bootstrap stability {pct(r.mean_stability)} · {pct(r.noise_frac)} unassigned
        {r.ari_all !== undefined && ` · agreement with reference call types (ARI) ${r.ari_all.toFixed(2)}`}.
        Unstable types are flagged, not hidden.</p>
      <div className="rep-grid">
        {data.call_types.map((c: any) => (
          <div key={c.id} className="card rep-card" style={{ borderTopColor: typeColor(c.label) }}>
            <div className="row space">
              <input className="name-input" defaultValue={c.name}
                onBlur={(e) => e.target.value !== c.name && api(`/api/clusters/${c.id}`, { method: 'PATCH', json: { name: e.target.value } }).then(reload)} />
              <span className="small muted">{c.size} calls</span>
            </div>
            {c.medoid_call_id && <Spec id={c.medoid_call_id} w={260} h={110} />}
            <div className="row gap small">
              <button className="small" onClick={() => c.medoid_call_id && openCall(c.medoid_call_id)}>▶ typical call</button>
              <button className="small ghost" onClick={() => show(c.label)}>more examples</button>
            </div>
            <div className="kv2 small">
              <span>Stability</span><span><Meter value={c.stability || 0} max={0.8} /> {pct(c.stability)}{(c.stability ?? 0) < 0.5 && <span className="warn-chip">unstable</span>}</span>
              <span>Labeled</span><span><Meter value={c.n_labeled} max={30} /> {c.n_labeled} {c.sufficiency.labels !== 'ok' && <span className="muted">({c.sufficiency.labels})</span>}</span>
            </div>
            <div className="small">{c.top_contexts.length ? c.top_contexts.map((t: any) => (
              <div key={t.context} className={t.significant ? '' : 'muted'}>{t.context}: {pct(t.p)} <span className="muted">({pct(t.ci[0])}–{pct(t.ci[1])})</span>{t.significant && ' ★'}</div>))
              : <span className="muted">No labeled context yet</span>}</div>
            {c.confounds.map((f: string) => <div key={f} className="warn small">⚠ Possible confound: {f}</div>)}
          </div>
        ))}
      </div>
      {open !== null && <div className="panel">
        <div className="panel-head"><h2>Examples of {data.call_types.find((c: any) => c.label === open)?.name}</h2><button className="ghost" onClick={() => setOpen(null)}>close</button></div>
        <div className="spec-grid">{examples.map((id) => <div key={id} className="spec-cell"><Spec id={id} w={140} h={70} onClick={() => openCall(id)} /></div>)}</div>
      </div>}
      <p className="fineprint">★ = co-occurrence significantly above the shuffled-label baseline (FDR 5%, bootstrap CI excludes 1).</p>
    </div>
  )
}
