import { validateReport, type Report } from './schema.js'

export type { Report }
export type Source = { path: string, file: File }
export type Assets = { worker: string | URL, wasm: string | URL, onMemory?: (linearBytes: number) => void }

export function identify(files: Source[], assets: Assets, signal?: AbortSignal): Promise<Report> {
  return new Promise((resolve, reject) => {
    signal?.throwIfAborted()
    if (!files.length || files.length > 10000) throw Error('Choose 1–10,000 files.')
    const worker = new Worker(assets.worker, {type: 'module', name: 'Lens'})
    function stop() {
      signal?.removeEventListener('abort', abort)
      worker.terminate()
    }
    function abort() {
      stop()
      reject(new DOMException('Inspection cancelled', 'AbortError'))
    }
    signal?.addEventListener('abort', abort, {once: true})
    worker.onerror = e => {
      stop()
      reject(Error(e.message || 'Could not load the Lens worker.'))
    }
    worker.onmessage = ({data}) => {
      stop()
      try {
        if (data.error || data.report?.error) throw Error(data.error || data.report.error)
        assets.onMemory?.(data.linearBytes)
        resolve(validateReport(data.report))
      } catch (e) { reject(e) }
    }
    try {
      worker.postMessage({files, wasm: new URL(assets.wasm, globalThis.location.href).href})
    } catch (e) { stop(); reject(e) }
  })
}
