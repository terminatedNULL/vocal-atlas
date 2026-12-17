import { useCallback, useEffect, useRef, useState } from 'react'

export async function api<T = any>(path: string, init?: RequestInit & { json?: any }): Promise<T> {
  const { json, ...rest } = init || {}
  const r = await fetch(path, {
    ...rest,
    headers: { ...(json !== undefined ? { 'Content-Type': 'application/json' } : {}), ...(rest.headers || {}) },
    body: json !== undefined ? JSON.stringify(json) : rest.body,
  })
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`)
  const ct = r.headers.get('content-type') || ''
  return (ct.includes('json') ? r.json() : r.text()) as Promise<T>
}

/** Subscribe to a project's live events (job progress, new calls, re-clusters, retrains). */
export function useProjectEvents(pid: number | string | undefined, onEvent: (e: any) => void) {
  const cb = useRef(onEvent)
  cb.current = onEvent
  useEffect(() => {
    if (!pid) return
    let ws: WebSocket | null = null
    let closed = false
    let retry: any
    const open = () => {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws'
      ws = new WebSocket(`${proto}://${location.host}/api/projects/${pid}/ws`)
      ws.onmessage = (m) => {
        try { cb.current(JSON.parse(m.data)) } catch { /* ignore */ }
      }
      ws.onclose = () => { if (!closed) retry = setTimeout(open, 2000) }
    }
    open()
    return () => { closed = true; clearTimeout(retry); ws?.close() }
  }, [pid])
}

/** Fetch JSON and refetch (debounced) whenever one of the given event types arrives. */
export function useLive<T = any>(path: string | null, pid: any, eventTypes: string[] = [], delay = 800) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const timer = useRef<any>(null)
  const load = useCallback(() => {
    if (!path) return
    api<T>(path).then((d) => { setData(d); setError(null) }).catch((e) => setError(String(e)))
  }, [path])
  useEffect(() => { load() }, [load])
  useProjectEvents(pid, (e) => {
    if (eventTypes.length === 0 || eventTypes.includes(e.type)) {
      clearTimeout(timer.current)
      timer.current = setTimeout(load, delay)
    }
  })
  return { data, error, reload: load, setData }
}

/** Resumable chunked upload; resumes from the server's byte count after a dropped connection. */
export async function uploadFile(pid: number, file: File, meta: any, onProgress: (f: number) => void,
  opts: { kind?: string; target_video_id?: number; offset_s?: number } = {}) {
  const key = `va-upload:${pid}:${file.name}:${file.size}:${file.lastModified}`
  let uid = localStorage.getItem(key)
  let received = 0
  let chunk = 8 * 1024 * 1024
  if (uid) {
    try { received = (await api(`/api/uploads/${uid}`)).received } catch { uid = null }
  }
  if (!uid) {
    const r = await api('/api/projects/' + pid + '/uploads', { method: 'POST', json: { filename: file.name, size: file.size, meta, ...opts } })
    uid = r.id as string
    chunk = r.chunk_size
    try { localStorage.setItem(key, uid) } catch { /* storage unavailable */ }
  }
  while (received < file.size) {
    const body = file.slice(received, received + chunk)
    let ok = false
    for (let attempt = 0; attempt < 5 && !ok; attempt++) {
      try {
        const r = await fetch(`/api/uploads/${uid}?offset=${received}`, { method: 'PUT', body })
        const j = await r.json()
        received = j.received
        ok = r.ok || r.status === 409
      } catch {
        await new Promise((res) => setTimeout(res, 1000 * (attempt + 1)))
        try { received = (await api(`/api/uploads/${uid}`)).received } catch { /* retry */ }
      }
    }
    if (!ok) throw new Error('upload failed after retries')
    onProgress(received / file.size)
  }
  const v = await api(`/api/uploads/${uid}/complete`, { method: 'POST' })
  try { localStorage.removeItem(key) } catch { /* ignore */ }
  return v
}

export const CTX_COLORS = ['#4fb3bf', '#e8a33d', '#d9534f', '#8e7cc3', '#5cb85c', '#f06fa0', '#7a9cc6', '#c2b280', '#a0d468', '#ff8a65']
export const TYPE_COLORS = ['#4e79a7', '#f28e2b', '#e15759', '#76b7b2', '#59a14f', '#edc948', '#b07aa1', '#ff9da7',
  '#9c755f', '#bab0ac', '#86bcb6', '#d4a6c8', '#8cd17d', '#f1ce63', '#a0cbe8', '#ffbe7d']
export const typeColor = (t: number) => (t < 0 ? '#555b66' : TYPE_COLORS[t % TYPE_COLORS.length])
export const pct = (x: number | null | undefined, d = 0) => (x === null || x === undefined ? '–' : `${(x * 100).toFixed(d)}%`)
export const fmtT = (s: number) => {
  const m = Math.floor(s / 60)
  return `${m}:${(s - m * 60).toFixed(1).padStart(4, '0')}`
}
