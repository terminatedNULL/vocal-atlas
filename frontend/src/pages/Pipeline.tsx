import { useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { api, useLive, useProjectEvents } from '../api'

const STAGES = ['extract', 'detect', 'embed', 'assign', 'context', 'predict']
const LABEL: Record<string, string> = { extract: 'Extract audio', detect: 'Detect calls', embed: 'Embed', assign: 'Find call type',
  context: 'Link context', predict: 'Predict' }

export function Pipeline() {
  const { pid } = useParams()
  const { data: videos, reload: reloadVideos } = useLive<any[]>(`/api/projects/${pid}/videos`, pid, ['video', 'video_ready', 'calls'], 500)
  const [jobs, setJobs] = useState<Record<number, any>>({})
  const { data: init } = useLive<any[]>(`/api/projects/${pid}/jobs?limit=2000`, pid, [])
  const all = useMemo(() => {
    const m: Record<number, any> = {}
    ;(init || []).forEach((j) => (m[j.id] = j))
    return { ...m, ...jobs }
  }, [init, jobs])
  useProjectEvents(pid, (e) => { if (e.type === 'job') setJobs((x) => ({ ...x, [e.id]: e })) })

  // latest job per (video, stage)
  const byVideo: Record<number, Record<string, any>> = {}
  const globals: any[] = []
  Object.values(all).sort((a: any, b: any) => a.id - b.id).forEach((j: any) => {
    if (j.video_id) (byVideo[j.video_id] ||= {})[j.stage] = j
    else globals.push(j)
  })
  const lane = (v: any) => {
    const js = byVideo[v.id] || {}
    for (let i = STAGES.length - 1; i >= 0; i--) {
      const j = js[STAGES[i]]
      if (j) return j.status === 'done' && i === STAGES.length - 1 ? 'done' : STAGES[i]
    }
    return 'extract'
  }
  const lanes = [...STAGES, 'done']
  return (
    <div className="page wide">
      <h1>Pipeline monitor</h1>
      <p className="muted">Each video moves through the stages as jobs finish. Re-clustering and retraining are global and run on a schedule.</p>
      <div className="lanes">
        {lanes.map((st) => (
          <div className="lane" key={st}>
            <div className="lane-head">{st === 'done' ? 'Ready' : LABEL[st]}</div>
            {(videos || []).filter((v) => lane(v) === st).map((v) => {
              const j = (byVideo[v.id] || {})[st === 'done' ? 'predict' : st]
              return (
                <div key={v.id} className={`vcard ${j?.status}`}>
                  <Link to={`/p/${pid}/videos/${v.id}`} className="vcard-title">{v.filename}</Link>
                  <div className="small muted">{v.duration_s ? `${(v.duration_s / 60).toFixed(1)} min` : ''} · {v.n_calls} calls</div>
                  {j && j.status !== 'done' && <div className="bar"><div style={{ width: `${(j.progress || 0) * 100}%` }} /></div>}
                  {j && st !== 'done' && <div className="small">{j.status}{Object.entries(j.counts || {}).filter(([k]) => k !== 'warnings').slice(0, 3)
                    .map(([k, val]) => ` · ${k.replace(/_/g, ' ')} ${val}`).join('')}</div>}
                  {v.warnings?.length > 0 && <div className="small warn">⚠ {v.warnings.length} audio warning{v.warnings.length > 1 ? 's' : ''}</div>}
                  {j?.status === 'failed' && <>
                    <pre className="err small">{(j.error || '').split('\n')[0]}</pre>
                    <button className="small" onClick={() => api(`/api/videos/${v.id}/reprocess?from_stage=${st}`, { method: 'POST' }).then(reloadVideos)}>Retry</button>
                  </>}
                </div>
              )
            })}
          </div>
        ))}
      </div>
      <h2>Global jobs</h2>
      <table className="tbl">
        <thead><tr><th>#</th><th>Step</th><th>Status</th><th>Result</th><th>Finished</th></tr></thead>
        <tbody>{globals.slice(-15).reverse().map((j) => (
          <tr key={j.id}><td>{j.id}</td><td>{j.stage}</td><td>{j.status}</td>
            <td className="small">{j.status === 'failed' ? <span className="err">{(j.error || '').split('\n')[0]}</span> :
              Object.entries(j.counts || {}).map(([k, v]) => `${k.replace(/_/g, ' ')}: ${v}`).join(' · ')}</td>
            <td className="small muted">{j.finished_at ? new Date(j.finished_at + 'Z').toLocaleTimeString() : ''}</td></tr>))}
        </tbody>
      </table>
    </div>
  )
}
