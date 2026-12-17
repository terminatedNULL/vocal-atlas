import { useEffect, useState } from 'react'
import { useParams } from 'react-router-dom'
import { api, CTX_COLORS, pct, useLive } from '../api'
import { Empty, LearningCurveChart, Spec, TypeChip, playCall, useOpenCall } from '../components'

export function Learning() {
  const { pid } = useParams()
  const { data: lc } = useLive<any[]>(`/api/projects/${pid}/learning-curve`, pid, ['retrain'])
  return (
    <div className="page wide">
      <h1>Learning curve</h1>
      <p className="muted">Each retrain is a new model version, scored on the same held-out recording sessions (never on clips from training sessions),
        next to a model trained on shuffled labels. The gap between the two lines is the evidence that calls carry context information.</p>
      <section className="panel"><LearningCurveChart curve={lc || []} height={380} /></section>
      {lc && lc.length > 0 && <table className="tbl">
        <thead><tr><th>Version</th><th>Labels</th><th>Train / test calls</th><th>Held-out acc.</th><th>Macro F1</th><th>Top-3</th><th>Shuffled</th><th>Majority</th><th>Calibration err.</th><th>Clusters</th></tr></thead>
        <tbody>{[...lc].reverse().map((m) => (
          <tr key={m.id}><td>v{m.version}</td><td>{m.n_labeled}</td><td>{m.n_train} / {m.n_test}</td><td><b>{pct(m.heldout_accuracy, 1)}</b></td>
            <td>{pct(m.heldout_macro_f1, 1)}</td><td>{pct(m.heldout_top3, 1)}</td><td>{pct(m.shuffled_baseline_accuracy, 1)}</td><td>{pct(m.majority_baseline, 1)}</td>
            <td>{m.ece !== undefined ? m.ece.toFixed(3) : '–'}</td><td>{m.n_clusters ?? '–'}</td></tr>))}
        </tbody>
      </table>}
      {lc?.length ? <p className="fineprint">Held-out sessions: {lc[lc.length - 1].heldout_sessions?.join(', ')}.</p> : null}
    </div>
  )
}

export function Teach() {
  const { pid } = useParams()
  const [strategy, setStrategy] = useState('uncertainty')
  const { data: proj } = useLive<any>(`/api/projects/${pid}`, pid, [])
  const { data: queue, reload, setData } = useLive<any[]>(`/api/projects/${pid}/label-queue?n=12&strategy=${strategy}`, pid, ['retrain'])
  const { data: rep } = useLive<any>(`/api/projects/${pid}/repertoire`, pid, ['recluster'])
  const [labeler, setLabeler] = useState(() => { try { return localStorage.getItem('va-labeler') || '' } catch { return '' } })
  const [done, setDone] = useState(0)
  const [msg, setMsg] = useState('')
  const openCall = useOpenCall()
  const names: Record<number, string> = Object.fromEntries((rep?.call_types || []).map((c: any) => [c.label, c.name]))
  useEffect(() => { if (queue?.length) playCall(queue[0].id) }, [queue?.[0]?.id])

  const label = async (id: number, lab: string) => {
    try { localStorage.setItem('va-labeler', labeler) } catch { /* ignore */ }
    const r = await api(`/api/calls/${id}/label`, { method: 'POST', json: { label: lab, labeler: labeler || null } })
    setDone((d) => d + 1)
    if (r.retrain_queued) setMsg('Enough new labels: a retrain is queued.')
    setData((q) => (q || []).filter((c) => c.id !== id))
    if ((queue?.length || 0) <= 2) reload()
  }
  return (
    <div className="page wide">
      <div className="row space">
        <h1 className="tight">Teach it</h1>
        <div className="row gap small">
          <span>Labeler <input className="inline" value={labeler} onChange={(e) => setLabeler(e.target.value)} placeholder="your name" /></span>
          <select value={strategy} onChange={(e) => setStrategy(e.target.value)}>
            <option value="uncertainty">Most uncertain first (active learning)</option>
            <option value="balanced">Spread by call type, ensemble disagreement</option>
            <option value="random">Random sample</option>
          </select>
        </div>
      </div>
      <p className="muted">These are the calls the model is least sure about, spread across call types, so each label teaches it the most.
        Listen, look at the clip if you need to, and pick what was going on. {done > 0 && <b>{done} labeled this session. </b>}{msg}</p>
      {!queue ? 'Loading…' : queue.length === 0 ? <Empty>Nothing left to label right now.</Empty> : (
        <div className="teach-grid">{queue.map((c, i) => (
          <div key={c.id} className={`card teach ${i === 0 ? 'focus' : ''}`}>
            <Spec id={c.id} w={240} h={100} />
            <div className="row space small">
              <TypeChip t={c.cluster_label} name={names[c.cluster_label]} />
              <span className="muted">{c.prediction ? `guess: ${c.prediction.top_context} ${pct(c.prediction.top_prob)}` : 'no model yet'}</span>
            </div>
            <div className="row gap small"><button className="small" onClick={() => playCall(c.id)}>▶ play</button>
              <button className="small ghost" onClick={() => openCall(c.id)}>details / video</button></div>
            <div className="ctx-buttons">{(proj?.contexts || []).map((k: string, j: number) => (
              <button key={k} className="small" style={{ borderColor: CTX_COLORS[j % 10] }} onClick={() => label(c.id, k)}>{k}</button>))}</div>
          </div>))}
        </div>)}
    </div>
  )
}
