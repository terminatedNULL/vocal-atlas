import { createRoot } from 'react-dom/client'
import { BrowserRouter, NavLink, Outlet, Route, Routes, useParams } from 'react-router-dom'
import './styles.css'
import { useLive } from './api'
import { CallProvider } from './components'
import { Projects, NewProject } from './pages/Projects'
import { ProjectHome } from './pages/Home'
import { Upload } from './pages/Upload'
import { Pipeline } from './pages/Pipeline'
import { Videos, Player } from './pages/Player'
import { CallMapPage } from './pages/CallMap'
import { Repertoire } from './pages/Repertoire'
import { Sequences } from './pages/Sequences'
import { Dictionary } from './pages/Dictionary'
import { Learning, Teach } from './pages/Learning'
import { Translator } from './pages/Translator'
import { ExportPage, Shared } from './pages/Export'

function ProjectLayout() {
  const { pid } = useParams()
  const { data: p } = useLive(`/api/projects/${pid}`, pid, [])
  const items: [string, string][] = [
    ['', 'Overview'], ['upload', 'Upload'], ['pipeline', 'Pipeline'], ['videos', 'Videos & player'],
    ['map', 'Call map'], ['repertoire', 'Repertoire'], ['sequences', 'Sequences'], ['dictionary', 'Context dictionary'],
    ['learning', 'Learning curve'], ['teach', 'Teach it'], ['translate', 'Translator'], ['export', 'Export & share'],
  ]
  return (
    <CallProvider pid={pid!}>
      <div className="layout">
        <aside className="side">
          <NavLink to="/" className="brand">Vocal Atlas</NavLink>
          <div className="proj-name">{p?.name}<div className="muted small">{p?.species}</div></div>
          <nav>
            {items.map(([to, label]) => (
              <NavLink key={to} end={to === ''} to={`/p/${pid}/${to}`} className={({ isActive }) => (isActive ? 'active' : '')}>{label}</NavLink>
            ))}
          </nav>
          <div className="side-foot">Outputs show what calls <i>co-occur with</i>, never what an animal “said”.</div>
        </aside>
        <main className="main"><Outlet /></main>
      </div>
    </CallProvider>
  )
}

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Projects />} />
        <Route path="/new" element={<NewProject />} />
        <Route path="/shared/:token" element={<Shared />} />
        <Route path="/p/:pid" element={<ProjectLayout />}>
          <Route index element={<ProjectHome />} />
          <Route path="upload" element={<Upload />} />
          <Route path="pipeline" element={<Pipeline />} />
          <Route path="videos" element={<Videos />} />
          <Route path="videos/:vid" element={<Player />} />
          <Route path="map" element={<CallMapPage />} />
          <Route path="repertoire" element={<Repertoire />} />
          <Route path="sequences" element={<Sequences />} />
          <Route path="dictionary" element={<Dictionary />} />
          <Route path="learning" element={<Learning />} />
          <Route path="teach" element={<Teach />} />
          <Route path="translate" element={<Translator />} />
          <Route path="translate/:vid" element={<Translator />} />
          <Route path="export" element={<ExportPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}

createRoot(document.getElementById('root')!).render(<App />)
