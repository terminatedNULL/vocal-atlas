import { useEffect, useRef, useState } from 'react'
import { useParams } from 'react-router-dom'
import cytoscape from 'cytoscape'
import { api, typeColor, useLive } from '../api'
import { Empty, Spec, Stat, useOpenCall } from '../components'

export function Sequences() {
  const { pid } = useParams()
  const { data, reload } = useLive<any>(`/api/projects/${pid}/sequences`, pid, ['sequences'])
  const { data: rep } = useLive<any>(`/api/projects/${pid}/repertoire`, pid, ['recluster'])
  const el = useRef<HTMLDivElement>(null)
  const openCall = useOpenCall()
  const [minCount, setMinCount] = useState(5)
  const [onlyEnriched, setOnlyEnriched] = useState(false)
  const medoid: Record<number, number> = Object.fromEntries((rep?.call_types || []).map((c: any) => [c.label, c.medoid_call_id]))

  useEffect(() => {
    if (!data?.edges || !el.current) return
    const edges = data.edges.filter((e: any) => e.count >= minCount && (!onlyEnriched || (e.z > 2 && e.p_value < 0.05)))
    const maxC = Math.max(1, ...edges.map((e: any) => e.count))
    const cy = cytoscape({
      container: el.current,
      elements: [
        ...data.vocab.map((v: any) => ({ data: { id: `n${v.label}`, label: `${v.name}\n${v.count}`, color: typeColor(v.label), size: 24 + Math.sqrt(v.count) * 2, t: v.label } })),
        ...edges.map((e: any, i: number) => ({ data: { id: `e${i}`, source: `n${e.source}`, target: `n${e.target}`, w: 1 + 7 * e.count / maxC,
          color: e.z > 2 && e.p_value < 0.05 ? '#ffd166' : '#6c7a8c', label: `${(e.p * 100).toFixed(0)}%` } })),
      ],
      style: [
        { selector: 'node', style: { 'background-color': 'data(color)', label: 'data(label)', color: '#e6e9ef', 'font-size': 10,
          'text-wrap': 'wrap', 'text-valign': 'bottom', 'text-margin-y': 4, width: 'data(size)', height: 'data(size)' } as any },
        { selector: 'edge', style: { width: 'data(w)', 'line-color': 'data(color)', 'target-arrow-color': 'data(color)', 'target-arrow-shape': 'triangle',
          'curve-style': 'bezier', 'control-point-step-size': 30, label: 'data(label)', 'font-size': 8, color: '#aab', 'loop-direction': '-45deg', 'loop-sweep': '40deg', opacity: 0.85 } as any },
      ],
      layout: { name: 'cose', animate: false, nodeRepulsion: () => 9000, idealEdgeLength: () => 120 } as any,
    })
    cy.on('tap', 'node', (ev) => { const m = medoid[ev.target.data('t')]; if (m) openCall(m) })
    return () => cy.destroy()
  }, [data, minCount, onlyEnriched, rep])

  if (!data) return <div className="page">Loading…</div>
  if (data.status !== 'ok') return <div className="page"><h1>Sequences</h1><Empty>{data.status}. Sequence analysis runs after re-clustering.
    <div><button onClick={() => api(`/api/projects/${pid}/run/sequences`, { method: 'POST' }).then(() => setTimeout(reload, 1500))}>Run now</button></div></Empty></div>
  const lm = data.language_model || {}
  return (
    <div className="page wide">
      <h1>Sequences</h1>
      <p className="muted">Calls are grouped into bouts (gaps under {data.bout_gap_s}s). Arrows show “A is followed by B”; gold arrows occur
        more often than in within-bout shuffles (z &gt; 2). Click a node to hear its typical call.</p>
      <div className="stats">
        <Stat label="bouts" value={data.n_bouts} sub={`${data.n_tokens} calls`} />
        <Stat label="next-call perplexity" value={lm.perplexity?.toFixed(2) ?? '–'} sub={`shuffled order ${lm.perplexity_shuffled_order?.toFixed(2) ?? '–'} · unigram ${lm.perplexity_unigram?.toFixed(2) ?? '–'}`} />
        <Stat label="verdict" value={<span className="stat-text">{lm.order_effect || '–'}</span>} sub={`trained on ${lm.train_bouts ?? 0} bouts, tested on ${lm.test_bouts ?? 0} held-out`} />
      </div>
      <div className="row gap small">
        <label>Min transitions <input type="range" min={1} max={40} value={minCount} onChange={(e) => setMinCount(+e.target.value)} /> {minCount}</label>
        <label><input type="checkbox" checked={onlyEnriched} onChange={(e) => setOnlyEnriched(e.target.checked)} /> only enriched</label>
      </div>
      <div ref={el} className="graph" />
      <h2>Recurring motifs</h2>
      {data.motifs.length === 0 ? <Empty>No motif is enriched over shuffled bouts yet.</Empty> : (
        <table className="tbl">
          <thead><tr><th>Motif</th><th>Seen</th><th>Expected if order were random</th><th>Enrichment</th><th>p</th></tr></thead>
          <tbody>{data.motifs.map((m: any, i: number) => (
            <tr key={i}><td><div className="row gap">{m.tokens.map((t: number, j: number) => <span key={j} className="row" style={{ gap: 4 }}>
              {medoid[t] && <Spec id={medoid[t]} w={60} h={30} onClick={() => openCall(medoid[t])} />}<span className="small">{m.names[j]}</span>{j < m.tokens.length - 1 && '→'}</span>)}</div></td>
              <td>{m.count}</td><td>{m.expected.toFixed(1)}</td><td>×{m.enrichment.toFixed(2)}</td><td>{m.p_value.toFixed(3)}</td></tr>))}
          </tbody>
        </table>)}
    </div>
  )
}
