import { useEffect, useMemo, useRef, useState } from 'react'
import createScatterplot from 'regl-scatterplot'
import { CTX_COLORS, TYPE_COLORS, useLive } from '../api'
import { Spec, TypeChip, useOpenCall } from '../components'
import { useParams } from 'react-router-dom'

type ColorBy = 'cluster' | 'context' | 'predicted' | 'individual' | 'video'

export function CallMapPage() {
  const { pid } = useParams()
  return (
    <div className="page wide">
      <h1>Call map</h1>
      <p className="muted">Every detected call, placed so that similar-sounding calls sit together (UMAP of encoder embeddings).
        Click a dot to hear it; hold <kbd>Shift</kbd> and drag to lasso a group.</p>
      <CallMap pid={pid!} height={600} />
    </div>
  )
}

export function CallMap({ pid, height = 500, compact = false }: { pid: string; height?: number; compact?: boolean }) {
  const { data } = useLive<any>(`/api/projects/${pid}/calls/map`, pid, ['recluster', 'calls_assigned', 'retrain'], 1500)
  const { data: rep } = useLive<any>(`/api/projects/${pid}/repertoire`, pid, ['recluster'])
  const [colorBy, setColorBy] = useState<ColorBy>('cluster')
  const [sel, setSel] = useState<number[]>([])
  const [hover, setHover] = useState<any>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const sp = useRef<any>(null)
  const openCall = useOpenCall()
  const pts: any[] = data?.points || []
  const names: Record<number, string> = useMemo(() => Object.fromEntries((rep?.call_types || []).map((c: any) => [c.label, c.name])), [rep])

  const { cats, catIndex } = useMemo(() => {
    const key = (p: any) => colorBy === 'cluster' ? p.cluster : colorBy === 'context' ? p.context : colorBy === 'predicted' ? p.predicted
      : colorBy === 'individual' ? p.individual : p.video_id
    const vals = Array.from(new Set(pts.map(key))).sort((a: any, b: any) => (a === null ? 1 : b === null ? -1 : a < b ? -1 : 1))
    return { cats: vals, catIndex: pts.map((p) => vals.indexOf(key(p))) }
  }, [pts, colorBy])

  const colorOf = (v: any) => {
    if (v === null || v === undefined || v === -1) return '#4a505a'
    if (colorBy === 'cluster') return TYPE_COLORS[v % TYPE_COLORS.length]
    const i = cats.indexOf(v)
    return (colorBy === 'context' || colorBy === 'predicted' ? CTX_COLORS : TYPE_COLORS)[i % 10]
  }

  useEffect(() => {
    const s = createScatterplot({ canvas: canvas.current!, width: 'auto', height: 'auto', pointSize: compact ? 3 : 4,
      backgroundColor: [0.07, 0.08, 0.1, 1], lassoColor: [1, 0.82, 0.4, 1], pointColorHover: [1, 1, 1, 1], deselectOnDblClick: true } as any)
    s.subscribe('select', ({ points }: any) => setSel(points))
    s.subscribe('deselect', () => setSel([]))
    s.subscribe('pointOver', (i: number) => setHover(i))
    s.subscribe('pointOut', () => setHover(null))
    sp.current = s
    return () => s.destroy()
  }, [])

  useEffect(() => {
    const s = sp.current
    if (!s || !pts.length) return
    const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y)
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
    const nx = (x: number) => ((x - x0) / (x1 - x0 || 1)) * 1.8 - 0.9
    const ny = (y: number) => ((y - y0) / (y1 - y0 || 1)) * 1.8 - 0.9
    s.set({ colorBy: 'valueA', pointColor: cats.map(colorOf), opacity: 0.85 })
    s.draw({ x: xs.map(nx), y: ys.map(ny), valueA: catIndex })
  }, [pts, catIndex, cats])

  // single click (one point selected) opens the call
  useEffect(() => { if (sel.length === 1) openCall(pts[sel[0]].id) }, [sel])

  const selected = sel.map((i) => pts[i]).filter(Boolean)
  const selTypes = useMemo(() => {
    const m: Record<number, number> = {}
    selected.forEach((p) => (m[p.cluster] = (m[p.cluster] || 0) + 1))
    return Object.entries(m).sort((a, b) => b[1] - a[1])
  }, [sel])

  return (
    <div className="callmap">
      <div className="row space small">
        <div className="row gap">
          <span className="muted">Color by</span>
          {(['cluster', 'context', 'predicted', 'individual', 'video'] as ColorBy[]).map((c) => (
            <button key={c} className={`small ${colorBy === c ? 'primary' : 'ghost'}`} onClick={() => setColorBy(c)}>
              {c === 'cluster' ? 'call type' : c === 'context' ? 'labeled context' : c === 'predicted' ? 'predicted context' : c}</button>))}
        </div>
        <span className="muted">{pts.length.toLocaleString()} calls</span>
      </div>
      <div className="map-wrap" style={{ height }}>
        <canvas ref={canvas} style={{ width: '100%', height: '100%' }} />
        {hover !== null && pts[hover] && <div className="map-tip">
          <Spec id={pts[hover].id} w={140} h={70} />
          <div className="small">{pts[hover].cluster >= 0 ? names[pts[hover].cluster] || `Type ${pts[hover].cluster + 1}` : 'unassigned'}
            {pts[hover].context && ` · ${pts[hover].context}`}</div>
        </div>}
      </div>
      {!compact && <div className="legend">{cats.slice(0, 24).map((c: any) => (
        <span key={String(c)} className="leg"><i style={{ background: colorOf(c) }} />
          {colorBy === 'cluster' ? (c >= 0 ? names[c] || `Type ${c + 1}` : 'unassigned') : (c ?? 'none')}</span>))}</div>}
      {!compact && selected.length > 1 && (
        <div className="panel">
          <div className="panel-head"><h2>{selected.length} calls selected</h2>
            <span className="small">{selTypes.map(([t, n]) => <span key={t} style={{ marginRight: 8 }}><TypeChip t={+t} name={names[+t]} /> {n}</span>)}</span></div>
          <div className="spec-grid">{selected.slice(0, 48).map((p) => <div key={p.id} className="spec-cell" onClick={() => openCall(p.id)}><Spec id={p.id} w={120} h={60} onClick={() => openCall(p.id)} /></div>)}</div>
        </div>
      )}
    </div>
  )
}
