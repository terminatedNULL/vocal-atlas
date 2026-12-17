import { useRef, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { CTX_COLORS, fmtT, pct, typeColor, uploadFile, useLive } from '../api'
import { Empty, Spec, TypeChip, useOpenCall } from '../components'

export function Translator() {
  const { pid, vid } = useParams()
  const nav = useNavigate()
  const { data: videos } = useLive<any[]>(`/api/projects/${pid}/videos`, pid, ['video_ready'])
  const { data: proj } = useLive<any>(`/api/projects/${pid}`, pid, [])
  const { data: tr } = useLive<any>(vid ? `/api/videos/${vid}/translate` : null, pid, ['video_ready', 'retrain'])
  const [sel, setSel] = useState<any>(null)
  const [up, setUp] = useState<number | null>(null)
  const videoEl = useRef<HTMLVideoElement>(null)
  const openCall = useOpenCall()
  const ctxColor = (k: string) => CTX_COLORS[(proj?.contexts || []).indexOf(k) % 10] || '#888'
  const v = videos?.find((x) => x.id === +(vid || 0))

  const onUpload = async (f: File) => {
    setUp(0)
    const nv = await uploadFile(+pid!, f, { translate: true }, setUp)
    setUp(null)
    nav(`/p/${pid}/translate/${nv.id}`)
  }
  return (
    <div className="page wide">
      <h1>Translator</h1>
      <p className="muted">Pick a clip, or upload a new one, to get a timeline of its calls. Each call shows its type, the contexts it most often
        predicts, and the closest labeled reference calls to compare by ear. Treat this as evidence, not translation.</p>
      <div className="row gap">
        <select value={vid || ''} onChange={(e) => nav(`/p/${pid}/translate/${e.target.value}`)}>
          <option value="">Choose a video…</option>
          {(videos || []).map((x) => <option key={x.id} value={x.id}>{x.filename} ({x.n_calls} calls)</option>)}
        </select>
        <label className="btn">Upload a new clip<input type="file" hidden accept="video/*,audio/*" onChange={(e) => e.target.files?.[0] && onUpload(e.target.files[0])} /></label>
        {up !== null && <span className="small">uploading {pct(up)}…</span>}
      </div>
      {!vid ? <Empty>Choose a video to translate.</Empty> : !tr ? 'Loading…' : v && v.status !== 'ready' ? <Empty>This clip is still processing ({v.status}). The timeline fills in when it's ready.</Empty> : (
        <>
          {v?.has_video && <video ref={videoEl} className="video small-video" src={`/api/videos/${vid}/media`} controls />}
          {tr.model_version === null && <div className="banner warn">No context model yet: label some calls first. Call types are still shown.</div>}
          <div className="timeline">
            {tr.calls.map((c: any) => (
              <div key={c.call_id} className="tl-mark" title={c.statement || c.call_type_name}
                style={{ left: `${(c.onset_s / (v?.duration_s || 1)) * 100}%`, background: c.top_contexts[0] ? ctxColor(c.top_contexts[0].context) : typeColor(c.call_type) }}
                onClick={() => { setSel(c); if (videoEl.current) videoEl.current.currentTime = c.onset_s }} />))}
          </div>
          <div className="legend">{(proj?.contexts || []).map((k: string) => <span key={k} className="leg"><i style={{ background: ctxColor(k) }} />{k}</span>)}</div>
          <div className="grid2">
            <table className="tbl compact">
              <thead><tr><th>Time</th><th>Call type</th><th>Predicts</th></tr></thead>
              <tbody>{tr.calls.map((c: any) => (
                <tr key={c.call_id} className={`clickable ${sel?.call_id === c.call_id ? 'sel' : ''}`} onClick={() => { setSel(c); if (videoEl.current) videoEl.current.currentTime = Math.max(0, c.onset_s - 0.5) }}>
                  <td>{fmtT(c.onset_s)}</td><td><TypeChip t={c.call_type} name={c.call_type_name} />{c.low_confidence && <span className="warn-chip">low</span>}</td>
                  <td className="small">{c.top_contexts.map((t: any) => `${t.context} ${pct(t.probability)}`).join(' · ') || '–'}</td></tr>))}
              </tbody>
            </table>
            <div>{sel ? (
              <div className="panel sticky">
                <div className="panel-head"><h2>{fmtT(sel.onset_s)} · {sel.call_type_name}</h2></div>
                <Spec id={sel.call_id} w={340} h={130} />
                {sel.statement && <p className="statement">{sel.statement}</p>}
                {sel.top_contexts.map((t: any) => (
                  <div key={t.context} className="prob-row">
                    <span style={{ width: 90 }}>{t.context}</span>
                    <div className="bar grow"><div style={{ width: `${t.probability * 100}%`, background: ctxColor(t.context) }} /></div>
                    <span className="small">{pct(t.probability)}</span>
                    <span className="small muted">{t.type_rate !== null ? `type rate ${pct(t.type_rate)} (${pct(t.type_rate_ci?.[0])}–${pct(t.type_rate_ci?.[1])}), n=${t.n}` : ''}{t.significant ? ' ★' : ''}</span>
                  </div>))}
                <h3>Closest labeled reference calls</h3>
                <div className="row gap">{sel.references.length ? sel.references.map((r: any) => (
                  <div key={r.call_id} className="ref" onClick={() => openCall(r.call_id)}><Spec id={r.call_id} w={110} h={55} onClick={() => openCall(r.call_id)} />
                    <div className="small">{r.context} · d={r.distance}</div></div>)) : <span className="muted small">No labeled references yet.</span>}</div>
              </div>) : <Empty>Click a call on the timeline.</Empty>}
            </div>
          </div>
          <p className="fineprint">{tr.note}</p>
        </>)}
    </div>
  )
}
