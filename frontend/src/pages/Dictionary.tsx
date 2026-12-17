import { useMemo, useState } from 'react'
import { useParams } from 'react-router-dom'
import { api, pct, useLive } from '../api'
import { EChart, Empty, Stat, useOpenCall } from '../components'

export function Dictionary() {
  const { pid } = useParams()
  const [sources, setSources] = useState<string[]>(['human'])
  const [metric, setMetric] = useState<'p' | 'lift'>('lift')
  const { data } = useLive<any>(`/api/projects/${pid}/heatmap?sources=${sources.join(',')}`, pid, ['label', 'recluster', 'retrain'], 1500)
  const [cell, setCell] = useState<any>(null)
  const openCall = useOpenCall()

  const option = useMemo(() => {
    if (!data?.cells?.length) return null
    const types = data.call_types
    const ctx = data.contexts
    const ti: Record<number, number> = Object.fromEntries(types.map((t: any, i: number) => [t.label, i]))
    const vals = data.cells.map((c: any) => {
      const v = metric === 'lift' ? (c.lift ? Math.log2(c.lift) : -3) : c.p_context_given_type ?? 0
      return [ctx.indexOf(c.context), ti[c.call_type], +(v ?? 0).toFixed(3), c]
    })
    return {
      tooltip: { formatter: (p: any) => p.data[3].evidence + (p.data[3].significant ? '<br/><b>above shuffled baseline</b>' : '') },
      grid: { left: 150, right: 30, top: 30, bottom: 70 },
      xAxis: { type: 'category', data: ctx, axisLabel: { rotate: 30 }, splitArea: { show: true } },
      yAxis: { type: 'category', data: types.map((t: any) => `${t.name} (n=${t.n_labeled})${t.confounds.length ? ' ⚠' : ''}`), inverse: true },
      visualMap: metric === 'lift'
        ? { dimension: 2, min: -2, max: 2, calculable: true, orient: 'horizontal', left: 'center', bottom: 0, text: ['lift ×4', '×¼'], inRange: { color: ['#2c4a7a', '#1c1f26', '#e8a33d'] } }
        : { dimension: 2, min: 0, max: 1, calculable: true, orient: 'horizontal', left: 'center', bottom: 0, text: ['100%', '0%'], inRange: { color: ['#1c1f26', '#4fb3bf'] } },
      series: [{ type: 'heatmap', data: vals.map((v: any) => ({ value: v, itemStyle: v[3].significant ? { borderColor: '#ffd166', borderWidth: 2 } : {} })),
        label: { show: true, fontSize: 10, formatter: (p: any) => (p.data.value[3].n ? (metric === 'lift' ? `×${(p.data.value[3].lift ?? 0).toFixed(1)}` : pct(p.data.value[3].p_context_given_type)) : '') } }],
    }
  }, [data, metric])

  const showCell = async (p: any) => {
    const c = p.data.value[3]
    const ex = await api<number[]>(`/api/clusters/${c.call_type}/examples?project_id=${pid}&n=6`)
    setCell({ ...c, examples: ex })
  }

  return (
    <div className="page wide">
      <h1>Context dictionary</h1>
      <p className="muted">For each call type, how often each labeled context co-occurs (window {data?.window?.pre_s}s before to {data?.window?.post_s}s after the call),
        against what you'd expect by chance. Gold borders mark cells above a shuffled-label baseline with session-level bootstrap CIs.</p>
      <div className="row gap small">
        <span className="muted">Label sources</span>
        {['human', 'vlm', 'pose'].map((s) => <label key={s}><input type="checkbox" checked={sources.includes(s)}
          onChange={(e) => setSources((x) => (e.target.checked ? [...x, s] : x.filter((y) => y !== s)))} /> {s}</label>)}
        <span className="muted" style={{ marginLeft: 16 }}>Show</span>
        <button className={`small ${metric === 'lift' ? 'primary' : 'ghost'}`} onClick={() => setMetric('lift')}>lift vs base rate</button>
        <button className={`small ${metric === 'p' ? 'primary' : 'ghost'}`} onClick={() => setMetric('p')}>P(context | call type)</button>
      </div>
      {data && <div className="stats">
        <Stat label="labeled calls" value={data.n_labeled_calls} sub={`${data.n_sessions} sessions`} />
        <Stat label="mutual information" value={data.mutual_information_bits !== undefined ? `${data.mutual_information_bits.toFixed(2)} bits` : '–'}
          sub={data.mutual_information_shuffled_bits !== undefined ? `shuffled labels: ${data.mutual_information_shuffled_bits.toFixed(2)} bits` : ''} />
        <Stat label="labeler agreement" value={data.agreement?.cohens_kappa ?? '–'} sub={`Cohen's κ on ${data.agreement?.n_double_labeled ?? 0} double-labeled calls`} />
      </div>}
      {option ? <EChart option={option} height={Math.max(320, 36 * (data.call_types.length + 3))} onClick={showCell} />
        : <Empty>Label some behaviour in the player (or the Teach-it queue) and the dictionary fills in.</Empty>}
      {cell && <div className="panel">
        <div className="panel-head"><h2>{cell.evidence.split(' co-occurs')[0]} × {cell.context}</h2><button className="ghost" onClick={() => setCell(null)}>close</button></div>
        <p>{cell.evidence}. Permutation p = {cell.p_value}, FDR q = {cell.q_value}.
          {cell.response_rate ? ` In ${pct(cell.response_rate)} of cases a “${cell.context}” episode began right after the call (receiver response).` : ''}</p>
        <div className="row gap">{cell.examples.map((id: number) => <button key={id} className="small ghost" onClick={() => openCall(id)}>▶ example {id}</button>)}</div>
      </div>}
      {data?.call_types?.some((t: any) => t.confounds.length) && <div className="panel">
        <h2>Confound report</h2>
        {data.call_types.filter((t: any) => t.confounds.length).map((t: any) => <div key={t.label} className="warn small">⚠ {t.name}: {t.confounds.join(' ')}</div>)}
      </div>}
    </div>
  )
}
