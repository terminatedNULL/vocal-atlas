import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api, useLive } from '../api'
import { Empty } from '../components'

const STARTER = ['feeding', 'play', 'alarm', 'separation', 'reunion', 'aggression', 'resting']
const PRESETS: Record<string, { min: number; max: number }> = {
  Birds: { min: 1000, max: 12000 }, Dogs: { min: 100, max: 20000 }, Bats: { min: 15000, max: 120000 },
  Elephants: { min: 8, max: 1000 }, Dolphins: { min: 1000, max: 150000 }, 'Custom': { min: 500, max: 12000 },
}

export function Projects() {
  const { data, reload } = useLive<any[]>('/api/projects', null)
  const [seeding, setSeeding] = useState(false)
  const nav = useNavigate()
  return (
    <div className="page narrow">
      <header className="page-head">
        <h1>Vocal Atlas</h1>
        <p className="lede">Turn a pile of animal videos into a structured, ever-improving catalog of what each call type co-occurs with.</p>
      </header>
      <div className="row gap">
        <Link className="btn primary" to="/new">New project</Link>
        <button disabled={seeding} onClick={async () => {
          setSeeding(true)
          const r = await api('/api/demo/seed?videos=8&minutes=2', { method: 'POST' })
          nav(`/p/${r.project_id}/pipeline`)
        }}>{seeding ? 'Generating demo videos…' : 'Add bird demo project'}</button>
      </div>
      <div className="cards">
        {data?.length === 0 && <Empty>No projects yet. Create one, or add the demo to look around.</Empty>}
        {data?.map((p) => (
          <Link key={p.id} to={`/p/${p.id}`} className="card proj-card">
            <div className="card-title">{p.name} {p.is_demo && <span className="chip muted-chip">demo</span>}</div>
            <div className="muted">{p.species} · {p.setting}</div>
            <div className="small">{p.n_videos} videos · {p.n_calls.toLocaleString()} calls · encoder {p.encoder}</div>
          </Link>
        ))}
      </div>
      {data && data.length > 0 && <button className="ghost small" onClick={reload}>Refresh</button>}
    </div>
  )
}

export function NewProject() {
  const nav = useNavigate()
  const { data: enc } = useLive<any>('/api/encoders', null)
  const [f, setF] = useState({ name: '', species: '', setting: 'field', preset: 'Birds', freq_min_hz: 1000, freq_max_hz: 12000,
    individuals: '', contexts: STARTER.join(', '), encoder: '' })
  const set = (k: string, v: any) => setF((x) => ({ ...x, [k]: v }))
  const submit = async () => {
    const p = await api('/api/projects', { method: 'POST', json: {
      name: f.name || f.species, species: f.species, setting: f.setting, freq_min_hz: +f.freq_min_hz, freq_max_hz: +f.freq_max_hz,
      individuals: f.individuals.split(',').map((s) => s.trim()).filter(Boolean),
      contexts: f.contexts.split(',').map((s) => s.trim()).filter(Boolean), encoder: f.encoder || undefined } })
    nav(`/p/${p.id}/upload`)
  }
  return (
    <div className="page narrow">
      <h1>New project</h1>
      <p className="muted">One species per project. The frequency range sets detection and the spectrogram view; recordings
        whose sample rate can't reach it are flagged at upload.</p>
      <div className="form">
        <label>Species<input value={f.species} onChange={(e) => set('species', e.target.value)} placeholder="e.g. Eurasian blackbird" /></label>
        <label>Project name<input value={f.name} onChange={(e) => set('name', e.target.value)} placeholder="optional" /></label>
        <label>Recording setting
          <select value={f.setting} onChange={(e) => set('setting', e.target.value)}>
            {['field', 'aquarium', 'zoo', 'home pets', 'underwater'].map((s) => <option key={s}>{s}</option>)}
          </select>
        </label>
        <label>Frequency preset
          <select value={f.preset} onChange={(e) => { const p = PRESETS[e.target.value]; setF((x) => ({ ...x, preset: e.target.value, freq_min_hz: p.min, freq_max_hz: p.max })) }}>
            {Object.keys(PRESETS).map((k) => <option key={k}>{k}</option>)}
          </select>
        </label>
        <div className="row gap">
          <label>Min Hz<input type="number" value={f.freq_min_hz} onChange={(e) => set('freq_min_hz', e.target.value)} /></label>
          <label>Max Hz<input type="number" value={f.freq_max_hz} onChange={(e) => set('freq_max_hz', e.target.value)} /></label>
        </div>
        <label>Known individuals (comma separated, optional)<input value={f.individuals} onChange={(e) => set('individuals', e.target.value)} /></label>
        <label>Context labels (edit freely)<textarea rows={2} value={f.contexts} onChange={(e) => set('contexts', e.target.value)} /></label>
        <label>Audio encoder
          <select value={f.encoder} onChange={(e) => set('encoder', e.target.value)}>
            <option value="">default ({enc?.default})</option>
            {enc && Object.entries(enc.available).map(([k, ok]: any) => <option key={k} value={k} disabled={!ok}>{k}{ok ? '' : ' (not installed)'}</option>)}
          </select>
        </label>
        <button className="primary" disabled={!f.species} onClick={submit}>Create project</button>
      </div>
      <p className="fineprint">Discovery needs thousands of calls. A handful of videos will mostly give you detections, not a dictionary;
        the data-sufficiency meters show when each call type has enough examples.</p>
    </div>
  )
}
