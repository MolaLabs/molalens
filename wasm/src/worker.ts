import type {Job} from './index.js'

interface Reader extends WebAssembly.Exports {
  memory: WebAssembly.Memory
  prepare(size: number): number
  inspect(): number
  measure(seed: bigint):number
  diff():number
  compatibility():number
  result_size(): number
}

self.onmessage = async ({data}: MessageEvent<Job & {wasm:string}>) => {
  try {
    const {files, wasm} = data
    const response = await fetch(wasm, {credentials: 'same-origin'})
    if (!response.ok) throw Error('Could not load Lens WebAssembly.')
    const reader = new FileReaderSync()
    const {instance} = await WebAssembly.instantiate(await response.arrayBuffer(), {
      lens: {
        read(index: number, position: bigint, length: number, pointer: number) {
          const file = files[index].file
          const start = Number(position)
          if (!Number.isSafeInteger(start) || start < 0 || length < 0 ||
              start + length > file.size || length > 4194304) return 0
          const bytes = reader.readAsArrayBuffer(file.slice(start, start + length))
          new Uint8Array(api.memory.buffer, pointer, length).set(new Uint8Array(bytes))
          return bytes.byteLength
        },
      },
    })
    const api = instance.exports as Reader
    const input = new TextEncoder().encode(JSON.stringify(data.operation === "compatibility" ? data.reports : files.map(({file,path}) => [path,file.size])))
    const address = api.prepare(input.length)
    if (!address) throw Error('Lens input metadata exceeds 4 MiB.')
    new Uint8Array(api.memory.buffer, address, input.length).set(input)
    const result = data.operation === 'compatibility' ? api.compatibility() :
      data.operation === 'measure' ? api.measure(BigInt(data.seed)) :
      data.operation === 'diff' ? api.diff() : api.inspect()
    const output = new Uint8Array(api.memory.buffer, result, api.result_size())
    self.postMessage({report:JSON.parse(new TextDecoder().decode(output)), linearBytes:api.memory.buffer.byteLength})
  } catch (e) {
    self.postMessage({error: e instanceof Error ? e.message : 'Inspection failed.'})
  }
}
