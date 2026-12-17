import { validateReport, type Report } from './schema.js'

export type { Report }
export type Source = { path: string, file: File }
export type Assets = { worker: string | URL, wasm: string | URL, onMemory?: (linearBytes: number) => void }

type RecordData = Record<string, unknown>
export type CheckResult = {
  kind: 'check'
  model: string
  dataset: string
  checks: RecordData[]
  status: 'pass' | 'fail' | 'unknown' | 'warning'
  command: string
}
export type Difference = {kind: 'diff', before: string, after: string, layers: RecordData[], stats: Record<string, number>}
export type Measurements = {layers: RecordData[], value_bytes: number, reads: number}
export type Job = {files: Source[]} & (
  {operation: 'inspect' | 'diff'} |
  {operation: 'measure', seed: number} |
  {operation: 'compatibility', reports: RecordData[]}
)

function run<T>(job: Job, assets: Assets, signal?: AbortSignal): Promise<T> {
  return new Promise((resolve, reject) => {
    signal?.throwIfAborted()
    if (job.operation !== 'compatibility' && (!job.files.length || job.files.length > 10000)) throw Error('Choose 1–10,000 files.')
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
        resolve(data.report)
      } catch (e) { reject(e) }
    }
    try {
      worker.postMessage({...job, wasm: new URL(assets.wasm, globalThis.location.href).href})
    } catch (e) { stop(); reject(e) }
  })
}

export async function identify(files: Source[], assets: Assets, signal?: AbortSignal): Promise<Report> {
  return validateReport(await run({operation:'inspect',files}, assets, signal))
}

export function measure(file: Source, assets: Assets, signal?: AbortSignal, seed=42): Promise<Measurements> {
  if (!Number.isSafeInteger(seed) || seed < 0) throw Error('Use an unsigned integer seed.')
  return run({operation:'measure',files:[file],seed},assets,signal)
}

export function diff(before: Source, after: Source, assets: Assets, signal?: AbortSignal): Promise<Difference> {
  return run({operation:'diff',files:[before,after]},assets,signal)
}

export function check(model: Report, dataset: Report, assets: Assets, signal?: AbortSignal): Promise<CheckResult> {
  const reports = [model,dataset].map(value=>{
    const {schema_version,kind,source,modalities,spec,checks,coverage}=validateReport(value)
    return {schema_version,kind,source,modalities,spec,checks,coverage:{sample:coverage.sample}}
  })
  return run({operation:'compatibility',files:[],reports},assets,signal)
}
