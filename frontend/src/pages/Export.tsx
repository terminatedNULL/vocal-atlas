import { useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { api, pct, useLive } from '../api'
import { Empty, LearningCurveChart, Stat } from '../components'

export function ExportPage() {
  const { pid } = useParams()
  const nav = useNavigate()
  const [share, setShare] = useState<string | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const { data: mvs } = useLive<any[]>(`/api/projects/${pid}/model-versions`, pid, ['recluster', 'retrain', 'sequences'])
  const imp = async (f: File) => {
    try {
      const r = await api('/api/projects/import', { method: 'POST', json: JSON.parse(await f.text()) })
      nav(`/p/${r.project_id}`)
    } catch (e) { setErr(String(e)) }
  }
  return (
    <div className="page">
      <h1>Export &amp; share</h1>
      <div className="cards">
        <a className="card" href={`/api/projects/${pid}/export/calls.csv`}><div className="card-title">Calls CSV</div>
          <div className="small muted">One row per call: timing, band, type, predicted context and the model versions behind each value.</div></a>
        <a className="card" href={`/api/projects/${pid}/export/bundle.json`}><div className="card-title">Project bundle (JSON)</div>
          <div className="small muted">Everything except media: settings, calls, labels, reference annotations, call types, model-version history. Re-imports cleanly.</div></a>
        <label className="card clickable"><div className="card-title">Import a bundle</div>
          <div className="small muted">Creates a new project from a bundle JSON (annotations only, no media).</div>
          <input type="file" hidden accept=".json" onChange={(e) => e.target.files?.[0] && imp(e.target.files[0])} /></label>
        <div className="card"><div className="card-title">Read-only share link</div>
          <div className="small muted">A summary page with the repertoire, dictionary and learning curve.</div>
          {share ? <input readOnly value={`${location.origin}/shared/${share}`} onFocus={(e) => e.target.select()} />
            : <button onClick={() => api(`/api/projects/${pid}/share`, { method: 'POST' }).then((r) => setShare(r.token))}>Create link</button>}
        </div>
      </div>
      {err && <div className="err">{err}</div>}
      <p className="muted small">Annotated video clips: open any call (click a dot, row or node) and choose “Clip”.</p>
      <h2>Model versions</h2>
      <p className="muted small">Every derived result records the version and parameters that produced it.</p>
      <table className="tbl compact">
        <thead><tr><th>Kind</th><th>Name</th><th>Version</th><th>Key metrics</th><th>Created</th></tr></thead>
        <tbody>{(mvs || []).slice().reverse().map((m) => (
          <tr key={m.id}><td>{m.kind}</td><td>{m.name}</td><td>v{m.version}</td>
            <td className="small">{Object.entries(m.metrics || {}).filter(([, v]) => typeof v === 'number').slice(0, 4)
              .map(([k, v]: any) => `${k.replace(/_/g, ' ')} ${Number.isInteger(v) ? v : v.toFixed(3)}`).join(' · ')}</td>
            <td className="small muted">{new Date(m.created_at + 'Z').toLocaleString()}</td></tr>))}
        </tbody>
      </table>
    </div>
  )
}

export function Shared() {
  const { token } = useParams()
  const { data } = useLive<any>(`/api/shared/${token}`, null)
  if (!data) return <div className="page">Loading…</div>
  const s = data.summary
  return (
    <div className="page narrow">
      <h1>{s.project.name}</h1>
      <p className="muted">{s.project.species} · shared read-only view</p>
      <div className="stats">
        <Stat label="videos" value={s.n_videos} sub={`${s.hours.toFixed(2)} h`} />
        <Stat label="calls" value={s.n_calls.toLocaleString()} />
        <Stat label="call types" value={s.clustering?.n_clusters ?? '–'} />
        <Stat label="held-out accuracy" value={pct(s.context_model?.heldout_accuracy)} sub={`shuffled ${pct(s.context_model?.shuffled_baseline_accuracy)}`} />
      </div>
      <h2>Learning curve</h2>
      <LearningCurveChart curve={data.learning_curve} />
      <h2>Repertoire and what each type co-occurs with</h2>
      {data.repertoire.call_types.length ? (
        <table className="tbl">
          <thead><tr><th>Call type</th><th>Calls</th><th>Stability</th><th>Top contexts</th></tr></thead>
          <tbody>{data.repertoire.call_types.map((c: any) => (
            <tr key={c.id}><td>{c.name}</td><td>{c.size}</td><td>{pct(c.stability)}</td>
              <td className="small">{c.top_contexts.map((t: any) => `${t.context} ${pct(t.p)}${t.significant ? '★' : ''}`).join(' · ')}</td></tr>))}
          </tbody>
        </table>) : <Empty>No call types yet.</Empty>}
      <p className="fineprint">★ above shuffled-label baseline. Co-occurrence, not meaning.</p>
    </div>
  )
}
