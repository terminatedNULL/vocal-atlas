import { Link, useParams } from 'react-router-dom'
import { api, pct, useLive } from '../api'
import { Empty, LearningCurveChart, Stat } from '../components'
import { CallMap } from './CallMap'

export function ProjectHome() {
  const { pid } = useParams()
  const { data: s } = useLive<any>(`/api/projects/${pid}/summary`, pid, ['video_ready', 'recluster', 'retrain', 'label', 'calls'])
  const { data: lc } = useLive<any[]>(`/api/projects/${pid}/learning-curve`, pid, ['retrain'])
  if (!s) return <div className="page">Loading…</div>
  const run = s.clustering
  const cm = s.context_model
  const det = s.detection
  const processing = Object.entries(s.video_status).filter(([k]) => k !== 'ready').reduce((a, [, n]: any) => a + n, 0)
  return (
    <div className="page">
      <header className="page-head">
        <h1>{s.project.name}</h1>
        <div className="muted">{s.project.species} · {s.project.freq_min_hz}–{s.project.freq_max_hz} Hz · encoder {s.project.encoder}</div>
      </header>
      {s.warnings.length > 0 && <div className="banner warn">{s.warnings.map((w: string) => <div key={w}>⚠ {w}</div>)}</div>}
      <div className="stats">
        <Stat label="videos" value={s.n_videos} sub={processing ? <Link to="pipeline">{processing} processing</Link> : `${s.hours.toFixed(2)} h`} />
        <Stat label="detected calls" value={s.n_calls.toLocaleString()} sub={`${s.n_low_confidence} low-confidence`} />
        <Stat label="call types" value={run ? run.n_clusters : '–'} sub={run ? `stability ${pct(run.mean_stability)}` : 'not clustered yet'} />
        <Stat label="human labels" value={s.n_human_labels} sub={s.n_suggested_labels ? `${s.n_suggested_labels} suggested` : (s.vlm_configured ? '' : 'VLM suggestions off')} />
        <Stat label="detection P / R" value={det ? `${pct(det.precision)} / ${pct(det.recall)}` : '–'}
          sub={det ? `on ${(det.sample_s / 60).toFixed(1)} hand-labeled min` : <Link to="videos">label a sample</Link>} />
        <Stat label="held-out accuracy" value={cm?.heldout_accuracy !== undefined ? pct(cm.heldout_accuracy) : '–'}
          sub={cm?.shuffled_baseline_accuracy !== undefined ? `shuffled baseline ${pct(cm.shuffled_baseline_accuracy)}` : 'needs labels'} />
      </div>
      <div className="grid2">
        <section className="panel">
          <div className="panel-head"><h2>Call map</h2><Link to="map">Open →</Link></div>
          {run ? <CallMap pid={pid!} height={340} compact /> : <Empty>The map appears after the first clustering run (needs ~30 calls).</Empty>}
        </section>
        <section className="panel">
          <div className="panel-head"><h2>Is it getting smarter?</h2><Link to="learning">Details →</Link></div>
          <LearningCurveChart curve={lc || []} height={340} />
        </section>
      </div>
      <section className="panel">
        <div className="panel-head"><h2>Global steps</h2><span className="muted small">Run on a schedule; uploads never wait for them.</span></div>
        <div className="row gap">
          {['recluster', 'retrain', 'sequences'].map((st) => (
            <button key={st} onClick={() => api(`/api/projects/${pid}/run/${st}`, { method: 'POST' })}>Run {st} now</button>
          ))}
          {run && <span className="muted small">Last clustering: {run.n_calls} calls{run.ari_all !== undefined && ` · ARI vs reference types ${run.ari_all.toFixed(2)}`}</span>}
        </div>
      </section>
    </div>
  )
}
