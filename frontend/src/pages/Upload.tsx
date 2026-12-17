import { useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { uploadFile } from '../api'

type Item = { file: File; progress: number; status: string; video?: any; error?: string }

export function Upload() {
  const { pid } = useParams()
  const [items, setItems] = useState<Item[]>([])
  const [meta, setMeta] = useState({ recorded_at: '', location: '', camera: '', on_screen: '', notes: '' })
  const [drag, setDrag] = useState(false)

  const start = async (files: File[]) => {
    const base = items.length
    setItems((x) => [...x, ...files.map((file) => ({ file, progress: 0, status: 'queued' }))])
    const m = { ...meta, on_screen: meta.on_screen.split(',').map((s) => s.trim()).filter(Boolean) }
    // two at a time
    let next = 0
    const worker = async () => {
      while (next < files.length) {
        const i = next++
        const upd = (p: Partial<Item>) => setItems((x) => x.map((it, j) => (j === base + i ? { ...it, ...p } : it)))
        upd({ status: 'uploading' })
        try {
          const v = await uploadFile(+pid!, files[i], m, (f) => upd({ progress: f }))
          upd({ status: 'processing', video: v, progress: 1 })
        } catch (e: any) {
          upd({ status: 'failed', error: String(e) })
        }
      }
    }
    await Promise.all([worker(), worker()])
  }

  return (
    <div className="page">
      <h1>Upload videos</h1>
      <p className="muted">Drag in a batch. Large files upload in 8 MB chunks and resume where they stopped if the connection drops
        (reopen this page and drop the same file again). Audio is kept at its original sample rate.</p>
      <div className={`drop ${drag ? 'over' : ''}`}
        onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); start(Array.from(e.dataTransfer.files)) }}>
        <div>Drop video or audio files here</div>
        <label className="btn">Choose files<input type="file" multiple hidden accept="video/*,audio/*,.mkv,.flac,.wav"
          onChange={(e) => start(Array.from(e.target.files || []))} /></label>
      </div>
      <details className="panel">
        <summary>Sidecar metadata for this batch (optional)</summary>
        <div className="form two">
          <label>Recorded on<input type="date" value={meta.recorded_at} onChange={(e) => setMeta({ ...meta, recorded_at: e.target.value })} /></label>
          <label>Location<input value={meta.location} onChange={(e) => setMeta({ ...meta, location: e.target.value })} /></label>
          <label>Camera / mic<input value={meta.camera} onChange={(e) => setMeta({ ...meta, camera: e.target.value })} /></label>
          <label>Who is on screen<input value={meta.on_screen} onChange={(e) => setMeta({ ...meta, on_screen: e.target.value })} placeholder="comma separated" /></label>
          <label className="span2">Notes<input value={meta.notes} onChange={(e) => setMeta({ ...meta, notes: e.target.value })} /></label>
        </div>
        <p className="fineprint">Location, camera and date feed the confound report: a call type that only appears on one camera or day is flagged.</p>
      </details>
      {items.length > 0 && (
        <table className="tbl">
          <thead><tr><th>File</th><th>Size</th><th>Progress</th><th>Status</th></tr></thead>
          <tbody>{items.map((it, i) => (
            <tr key={i}>
              <td>{it.file.name}</td>
              <td>{(it.file.size / 1e6).toFixed(1)} MB</td>
              <td><div className="bar"><div style={{ width: `${it.progress * 100}%` }} /></div></td>
              <td>{it.status === 'processing' ? <Link to={`/p/${pid}/pipeline`}>processing →</Link> : it.status}
                {it.error && <div className="err small">{it.error}</div>}
                {it.video?.warnings?.map((w: string) => <div key={w} className="warn small">⚠ {w}</div>)}</td>
            </tr>))}
          </tbody>
        </table>
      )}
    </div>
  )
}
