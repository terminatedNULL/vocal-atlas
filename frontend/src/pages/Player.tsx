import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import WaveSurfer from 'wavesurfer.js'
import RegionsPlugin from 'wavesurfer.js/dist/plugins/regions.esm.js'
import SpectrogramPlugin from 'wavesurfer.js/dist/plugins/spectrogram.esm.js'
import { api, CTX_COLORS, fmtT, pct, typeColor, uploadFile, useLive } from '../api'
import { TypeChip, useOpenCall } from '../components'

export function Videos() {
  const { pid } = useParams()
  const { data, reload } = useLive<any[]>(`/api/projects/${pid}/videos`, pid, ['video', 'video_ready'])
  const attach = async (vid: number, file: File) => {
    const off = prompt('Offset of this audio file relative to the video start, in seconds', '0')
    await uploadFile(+pid!, file, {}, () => {}, { kind: 'audio_attachment', target_video_id: vid, offset_s: +(off || 0) })
    reload()
  }
  return (
    <div className="page">
      <h1>Videos</h1>
      <table className="tbl">
        <thead><tr><th>Video</th><th>Length</th><th>Calls</th><th>Status</th><th>Audio</th><th></th></tr></thead>
        <tbody>{(data || []).map((v) => {
          const a = v.probe?.streams?.find((s: any) => s.codec_type === 'audio')
          return (
            <tr key={v.id}>
              <td><Link to={`${v.id}`}>{v.filename}</Link><div className="small muted">{[v.meta?.recorded_at, v.meta?.location, v.meta?.camera].filter(Boolean).join(' · ')}</div></td>
              <td>{v.duration_s ? fmtT(v.duration_s) : '–'}</td>
              <td>{v.n_calls}</td>
              <td>{v.status}</td>
              <td className="small">{a ? `${a.codec_name} ${a.sample_rate} Hz ×${a.channels}` : ''}{v.audio_override_key && ' · separate audio attached'}
                {v.warnings?.map((w: string) => <div key={w} className="warn">⚠ {w}</div>)}</td>
              <td><label className="btn small ghost">Attach audio<input type="file" hidden accept="audio/*,.wav,.flac" onChange={(e) => e.target.files?.[0] && attach(v.id, e.target.files[0])} /></label>
                <Link className="btn small ghost" to={`/p/${pid}/translate/${v.id}`}>Translate</Link></td>
            </tr>)
        })}</tbody>
      </table>
    </div>
  )
}

const WINDOWS = [10, 30, 60]

export function Player() {
  const { pid, vid } = useParams()
  const [sp] = useSearchParams()
  const openCall = useOpenCall()
  const { data: proj } = useLive<any>(`/api/projects/${pid}`, pid, [])
  const { data: video } = useLive<any>(`/api/videos/${vid}`, pid, ['video_ready'])
  const { data: calls, reload: reloadCalls } = useLive<any[]>(`/api/videos/${vid}/calls`, pid, ['calls', 'calls_assigned', 'recluster', 'retrain', 'video_ready'])
  const { data: labels, reload: reloadLabels } = useLive<any[]>(`/api/videos/${vid}/labels`, pid, ['label'])
  const { data: refs, reload: reloadRefs } = useLive<any[]>(`/api/videos/${vid}/references`, pid, [])
  const videoEl = useRef<HTMLVideoElement>(null)
  const wsEl = useRef<HTMLDivElement>(null)
  const ws = useRef<WaveSurfer | null>(null)
  const regions = useRef<any>(null)
  const [win, setWin] = useState(30)
  const [t0, setT0] = useState(Math.max(0, Math.floor(+(sp.get('t') || 0) / 30) * 30))
  const [now, setNow] = useState(+(sp.get('t') || 0))
  const [mode, setMode] = useState<'view' | 'label' | 'reference'>('view')
  const [pending, setPending] = useState<{ start: number; end: number } | null>(null)
  const [refDraft, setRefDraft] = useState<{ onset_s: number; offset_s: number }[]>([])
  const [labeler, setLabeler] = useState(() => { try { return localStorage.getItem('va-labeler') || '' } catch { return '' } })
  const [ready, setReady] = useState(0)
  const duration = video?.duration_s || 0
  const t1 = Math.min(duration || t0 + win, t0 + win)
  const modeRef = useRef(mode)
  modeRef.current = mode

  // build wavesurfer for the current window
  useEffect(() => {
    if (!proj || !video || video.status === 'queued' || video.status === 'extracting') return
    const reg = RegionsPlugin.create()
    // decode at the recording's native rate (wavesurfer defaults to 8 kHz, which would cut everything above 4 kHz)
    const astream = video.probe?.streams?.find((s: any) => s.codec_type === 'audio')
    const sr = +(astream?.sample_rate || 48000)
    const w = WaveSurfer.create({
      container: wsEl.current!, height: 44, waveColor: '#5b6b80', progressColor: '#8fb3d9', cursorColor: '#ffd166',
      url: `/api/videos/${vid}/audio?start=${t0}&end=${t1}`, interact: true, normalize: true, sampleRate: sr,
      plugins: [reg, SpectrogramPlugin.create({ labels: true, height: 220, scale: 'linear', sampleRate: sr,
        frequencyMin: proj.freq_min_hz, frequencyMax: Math.min(proj.freq_max_hz, sr / 2), fftSamples: 1024, colorMap: 'roseus',
        labelsBackground: 'rgba(0,0,0,0.35)' })],
    })
    w.on('ready', () => setReady((x) => x + 1))
    w.setMuted(true) // the video element is the audible master clock
    w.on('interaction', (t: number) => { if (videoEl.current) videoEl.current.currentTime = t0 + t; setNow(t0 + t) })
    reg.on('region-clicked', (r: any, e: MouseEvent) => {
      e.stopPropagation()
      if (r.id.startsWith('call-')) {
        const id = +r.id.slice(5)
        if (videoEl.current) videoEl.current.currentTime = t0 + r.start
        openCall(id)
      }
    })
    reg.on('region-created', (r: any) => {
      if (r.id.startsWith('call-') || r.id.startsWith('ref-')) return
      if (modeRef.current === 'label') { setPending({ start: t0 + r.start, end: t0 + r.end }); r.remove() }
      else if (modeRef.current === 'reference') { setRefDraft((x) => [...x, { onset_s: t0 + r.start, offset_s: t0 + r.end }]); r.remove() }
      else r.remove()
    })
    ws.current = w
    regions.current = reg
    return () => { w.destroy(); ws.current = null }
  }, [proj, video?.status, vid, t0, t1])

  // drag-to-select in label/reference modes
  useEffect(() => {
    const reg = regions.current
    if (!reg) return
    if (mode === 'view') return
    const off = reg.enableDragSelection({ color: mode === 'label' ? 'rgba(255,209,102,0.25)' : 'rgba(120,220,120,0.3)' })
    return () => { try { off?.() } catch { /* ignore */ } }
  }, [mode, ready])

  // call boxes as regions
  useEffect(() => {
    const reg = regions.current
    const w = ws.current
    if (!reg || !w || !calls) return
    const draw = () => {
      reg.clearRegions()
      calls.filter((c) => c.offset_s > t0 && c.onset_s < t1).forEach((c) => reg.addRegion({
        id: `call-${c.id}`, start: Math.max(0, c.onset_s - t0), end: Math.min(t1 - t0, c.offset_s - t0), drag: false, resize: false,
        color: hexA(typeColor(c.cluster_label), c.low_confidence ? 0.18 : 0.38),
      }))
      ;[...(refs || []), ...refDraft].filter((r) => r.offset_s > t0 && r.onset_s < t1).forEach((r, i) => reg.addRegion({
        id: `ref-${i}`, start: r.onset_s - t0, end: r.offset_s - t0, drag: false, resize: false, color: 'rgba(0,0,0,0)',
        content: mkRef(),
      }))
    }
    if (w.getDuration() > 0) draw()
  }, [calls, refs, refDraft, ready])

  // video drives the cursor; page the window when playback leaves it
  useEffect(() => {
    const v = videoEl.current
    if (!v) return
    let raf = 0
    const tick = () => {
      const t = v.currentTime
      setNow(t)
      if (t >= t1 - 0.05 && t1 < duration && !v.paused) setT0(Math.floor(t / win) * win)
      else if (t < t0) setT0(Math.floor(t / win) * win)
      else ws.current?.setTime(Math.max(0, t - t0))
      if (!v.paused) raf = requestAnimationFrame(tick)
    }
    const onPlay = () => { raf = requestAnimationFrame(tick) }
    const onSeek = () => tick()
    v.addEventListener('play', onPlay)
    v.addEventListener('seeked', onSeek)
    if (!v.paused) onPlay()
    return () => { cancelAnimationFrame(raf); v.removeEventListener('play', onPlay); v.removeEventListener('seeked', onSeek) }
  }, [t0, t1, win, duration])

  useEffect(() => { const t = +(sp.get('t') || 0); if (videoEl.current && t) videoEl.current.currentTime = t }, [video?.id])

  const ctxColor = useMemo(() => {
    const m: Record<string, string> = {}
    ;(proj?.contexts || []).forEach((c: string, i: number) => (m[c] = CTX_COLORS[i % CTX_COLORS.length]))
    return (k: string) => m[k] || '#888'
  }, [proj])
  const inWin = (calls || []).filter((c) => c.offset_s > t0 && c.onset_s < t1)
  const labsInWin = (labels || []).filter((l) => l.end_s > t0 && l.start_s < t1 && !l.call_id)

  const saveLabel = async (label: string) => {
    if (!pending) return
    try { localStorage.setItem('va-labeler', labeler) } catch { /* ignore */ }
    await api(`/api/videos/${vid}/labels`, { method: 'POST', json: { ...pending, label, labeler: labeler || null } })
    setPending(null)
    reloadLabels()
  }
  const saveRefs = async () => {
    const existing = refs || []
    const s0 = existing.length ? Math.min(existing[0].sample_start_s, t0) : t0
    const s1 = existing.length ? Math.max(existing[0].sample_end_s, t1) : t1
    await api(`/api/videos/${vid}/references`, { method: 'PUT', json: { sample_start_s: s0, sample_end_s: s1,
      calls: [...existing.map((r) => ({ onset_s: r.onset_s, offset_s: r.offset_s, call_type: r.call_type })), ...refDraft] } })
    setRefDraft([])
    reloadRefs()
    reloadCalls()
  }

  if (!video || !proj) return <div className="page">Loading…</div>
  return (
    <div className="page wide">
      <div className="row space">
        <h1 className="tight">{video.filename}</h1>
        <div className="row gap small">
          <Link to={`/p/${pid}/translate/${vid}`} className="btn ghost">Translator view</Link>
          {video.detection && <span className="muted">Detection on hand-labeled sample: P {pct(video.detection.precision)} · R {pct(video.detection.recall)}</span>}
        </div>
      </div>
      {video.warnings?.map((w: string) => <div key={w} className="banner warn">⚠ {w}</div>)}
      <div className="player">
        {video.has_video
          ? <video ref={videoEl} src={`/api/videos/${vid}/media`} controls className="video" />
          : <audio ref={videoEl as any} src={`/api/videos/${vid}/audio`} controls style={{ width: '100%' }} />}
        <div className="row space small">
          <div className="row gap">
            <button className="small" disabled={t0 <= 0} onClick={() => setT0(Math.max(0, t0 - win))}>◀ prev</button>
            <span>{fmtT(t0)} – {fmtT(t1)} of {fmtT(duration)}</span>
            <button className="small" disabled={t1 >= duration} onClick={() => setT0(t0 + win)}>next ▶</button>
            <select value={win} onChange={(e) => { const w = +e.target.value; setWin(w); setT0(Math.floor(now / w) * w) }}>
              {WINDOWS.map((w) => <option key={w} value={w}>{w}s window</option>)}
            </select>
          </div>
          <div className="row gap">
            <span className="muted">Mode:</span>
            {(['view', 'label', 'reference'] as const).map((m) => <button key={m} className={`small ${mode === m ? 'primary' : 'ghost'}`} onClick={() => setMode(m)}>
              {m === 'view' ? 'Explore' : m === 'label' ? 'Label behaviour' : 'Annotate calls (P/R)'}</button>)}
          </div>
        </div>
        <div ref={wsEl} className="wave-track" />
        <div className="label-track">
          {labsInWin.map((l) => (
            <div key={l.id} className={`lab ${l.source !== 'human' ? 'suggested' : ''} ${l.accepted === false ? 'rejected' : ''}`}
              title={`${l.label} · ${l.source}${l.labeler ? ' · ' + l.labeler : ''}`}
              style={{ left: `${Math.max(0, (l.start_s - t0) / (t1 - t0)) * 100}%`, width: `${(Math.min(t1, l.end_s) - Math.max(t0, l.start_s)) / (t1 - t0) * 100}%`, background: ctxColor(l.label) }}>
              {l.label}{l.source !== 'human' && <> <i>({l.source})</i>
                {l.accepted === null && <><button className="tiny" onClick={() => api(`/api/labels/${l.id}`, { method: 'PATCH', json: { accepted: true } }).then(reloadLabels)}>✓</button>
                  <button className="tiny" onClick={() => api(`/api/labels/${l.id}`, { method: 'PATCH', json: { accepted: false } }).then(reloadLabels)}>✕</button></>}</>}
            </div>))}
          <div className="now" style={{ left: `${Math.min(1, Math.max(0, (now - t0) / (t1 - t0))) * 100}%` }} />
        </div>
        {mode === 'label' && <div className="hint">Drag across the waveform to mark when a behaviour happens, then pick the context.
          Labeler name <input className="inline" value={labeler} onChange={(e) => setLabeler(e.target.value)} placeholder="your name" /> (used for agreement scores)</div>}
        {pending && <div className="picker">
          <span>{fmtT(pending.start)}–{fmtT(pending.end)}:</span>
          {proj.contexts.map((c: string) => <button key={c} className="small" style={{ borderColor: ctxColor(c) }} onClick={() => saveLabel(c)}>{c}</button>)}
          <button className="small ghost" onClick={() => setPending(null)}>cancel</button>
        </div>}
        {mode === 'reference' && <div className="hint">Drag a box over <b>every</b> call in this window, then mark it complete. Exhaustively
          annotated windows are used to measure detection precision and recall. {refDraft.length} new boxes.
          <button className="small primary" onClick={saveRefs}>Mark window as fully annotated</button></div>}
      </div>
      <table className="tbl compact">
        <thead><tr><th>Time</th><th>Call type</th><th>Band</th><th>Detection</th><th>Individual</th><th>Model predicts</th></tr></thead>
        <tbody>{inWin.map((c) => (
          <tr key={c.id} className="clickable" onClick={() => { if (videoEl.current) videoEl.current.currentTime = c.onset_s; openCall(c.id) }}>
            <td>{fmtT(c.onset_s)}</td>
            <td><TypeChip t={c.cluster_label} /></td>
            <td className="small">{Math.round(c.freq_low_hz)}–{Math.round(c.freq_high_hz)} Hz</td>
            <td>{pct(c.confidence)}{c.low_confidence && <span className="warn-chip">low</span>}</td>
            <td onClick={(e) => e.stopPropagation()}>
              <select value={c.individual || ''} onChange={(e) => api(`/api/calls/${c.id}`, { method: 'PATCH', json: { individual: e.target.value || null, caller_known: !!e.target.value } }).then(reloadCalls)}>
                <option value="">unknown</option>{proj.individuals.map((i: string) => <option key={i}>{i}</option>)}
              </select></td>
            <td className="small">{c.prediction ? `${c.prediction.top_context} ${pct(c.prediction.top_prob)}` : '–'}</td>
          </tr>))}
        </tbody>
      </table>
    </div>
  )
}

function hexA(hex: string, a: number) {
  const n = parseInt(hex.slice(1), 16)
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`
}
function mkRef() {
  const d = document.createElement('div')
  d.className = 'refbox'
  return d
}
