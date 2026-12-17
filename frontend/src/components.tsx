import { useEffect, useRef, useState, createContext, useContext } from 'react'
import { Link } from 'react-router-dom'
import * as echarts from 'echarts'
import { api, fmtT, pct, typeColor } from './api'

/** Global "inspect a call" drawer: any point, node or row can open it to play audio and jump to video. */
const CallCtx = createContext<(id: number | null) => void>(() => {})
export const useOpenCall = () => useContext(CallCtx)

export function CallProvider({ pid, children }: { pid: string; children: any }) {
  const [id, setId] = useState<number | null>(null)
  return (
    <CallCtx.Provider value={setId}>
      {children}
      {id !== null && <CallDrawer pid={pid} id={id} onClose={() => setId(null)} />}
    </CallCtx.Provider>
  )
}

export function playCall(id: number) {
  const a = new Audio(`/api/calls/${id}/audio`)
  a.play().catch(() => {})
  return a
}

function CallDrawer({ pid, id, onClose }: { pid: string; id: number; onClose: () => void }) {
  const [c, setC] = useState<any>(null)
  useEffect(() => { setC(null); api(`/api/calls/${id}`).then(setC); const a = playCall(id); return () => a.pause() }, [id])
  return (
    <div className="drawer">
      <div className="drawer-head">
        <b>Call #{id}</b>
        <button className="ghost" onClick={onClose}>✕</button>
      </div>
      <img className="spec-lg" src={`/api/calls/${id}/spectrogram.png?w=360&h=160`} alt="spectrogram" />
      <div className="row gap">
        <button onClick={() => playCall(id)}>▶ Play call</button>
        {c && <Link className="btn" to={`/p/${pid}/videos/${c.video_id}?t=${Math.max(0, c.onset_s - 1).toFixed(2)}`} onClick={onClose}>Open in video at {fmtT(c.onset_s)}</Link>}
        <a className="btn ghost" href={`/api/calls/${id}/clip.mp4`}>Clip</a>
      </div>
      {c && (
        <dl className="kv">
          <dt>Video</dt><dd>{c.video_filename}</dd>
          <dt>Time</dt><dd>{fmtT(c.onset_s)} – {fmtT(c.offset_s)} ({((c.offset_s - c.onset_s) * 1000).toFixed(0)} ms)</dd>
          <dt>Band</dt><dd>{Math.round(c.freq_low_hz)}–{Math.round(c.freq_high_hz)} Hz</dd>
          <dt>Call type</dt><dd><TypeChip t={c.cluster_label} /></dd>
          <dt>Detection</dt><dd>{pct(c.confidence)} {c.low_confidence && <span className="warn-chip">low confidence</span>}</dd>
          <dt>Individual</dt><dd>{c.individual || 'unknown'} {c.caller_known ? '' : <span className="muted">(caller not confirmed)</span>}</dd>
          <dt>Labeled context</dt><dd>{c.contexts.length ? c.contexts.join(', ') : <span className="muted">none</span>}</dd>
          {c.responses.length > 0 && <><dt>Followed by</dt><dd>{c.responses.join(', ')}</dd></>}
          {c.prediction && <><dt>Model predicts</dt><dd>{Object.entries(c.prediction.probs).sort((a: any, b: any) => b[1] - a[1]).slice(0, 3)
            .map(([k, v]: any) => `${k} ${pct(v)}`).join(' · ')}</dd></>}
        </dl>
      )}
      <p className="fineprint">Predictions describe what this call type co-occurs with in labeled footage, not what the animal “said”.</p>
    </div>
  )
}

export function TypeChip({ t, name }: { t: number; name?: string }) {
  return <span className="chip" style={{ background: typeColor(t) }}>{t < 0 ? 'unassigned' : name || `Type ${t + 1}`}</span>
}

export function Spec({ id, w = 160, h = 80, onClick }: { id: number; w?: number; h?: number; onClick?: () => void }) {
  return <img className="spec" loading="lazy" width={w} height={h} src={`/api/calls/${id}/spectrogram.png?w=${w}&h=${h}`}
    onClick={onClick || (() => playCall(id))} title="Click to play" alt="" />
}

export function EChart({ option, height = 320, onClick }: { option: any; height?: number; onClick?: (p: any) => void }) {
  const el = useRef<HTMLDivElement>(null)
  const chart = useRef<echarts.ECharts | null>(null)
  const clickRef = useRef(onClick)
  clickRef.current = onClick
  useEffect(() => {
    chart.current = echarts.init(el.current!, 'dark', { renderer: 'canvas' })
    chart.current.on('click', (p) => clickRef.current?.(p))
    const ro = new ResizeObserver(() => chart.current?.resize())
    ro.observe(el.current!)
    return () => { ro.disconnect(); chart.current?.dispose() }
  }, [])
  useEffect(() => { chart.current?.setOption({ backgroundColor: 'transparent', ...option }, true) }, [option])
  return <div ref={el} style={{ height, width: '100%' }} />
}

export function Stat({ label, value, sub }: { label: string; value: any; sub?: any }) {
  return <div className="stat"><div className="stat-v">{value}</div><div className="stat-l">{label}</div>{sub && <div className="stat-s">{sub}</div>}</div>
}

export function Meter({ value, max, label }: { value: number; max: number; label?: string }) {
  const f = Math.min(1, value / max)
  return (
    <div className="meter" title={label}>
      <div className="meter-fill" style={{ width: `${f * 100}%`, background: f < 0.33 ? '#d9534f' : f < 1 ? '#e8a33d' : '#5cb85c' }} />
    </div>
  )
}

export function Empty({ children }: { children: any }) {
  return <div className="empty">{children}</div>
}

export function LearningCurveChart({ curve, height = 260 }: { curve: any[]; height?: number }) {
  if (!curve?.length) return <Empty>No context model yet. It trains once enough calls have labels.</Empty>
  const x = curve.map((c) => `v${c.version}\n${c.n_labeled} labels`)
  const s = (k: string) => curve.map((c) => (c[k] === undefined || c[k] === null ? null : +c[k].toFixed(3)))
  return <EChart height={height} option={{
    tooltip: { trigger: 'axis' }, legend: { top: 0, textStyle: { fontSize: 11 } },
    grid: { left: 40, right: 16, top: 36, bottom: 44 },
    xAxis: { type: 'category', data: x, axisLabel: { fontSize: 10 } },
    yAxis: { type: 'value', min: 0, max: 1 },
    series: [
      { name: 'Held-out accuracy', type: 'line', data: s('heldout_accuracy'), symbolSize: 7, lineStyle: { width: 3 } },
      { name: 'Top-3 accuracy', type: 'line', data: s('heldout_top3') },
      { name: 'Shuffled-label baseline', type: 'line', data: s('shuffled_baseline_accuracy'), lineStyle: { type: 'dashed' } },
      { name: 'Cluster stability', type: 'line', data: s('cluster_stability'), lineStyle: { type: 'dotted' } },
    ],
  }} />
}
