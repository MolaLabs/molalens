import { chromium } from 'playwright'
import { createServer } from 'node:http'
import { mkdtempSync, unlinkSync, rmdirSync, readFileSync, readdirSync, statSync } from 'node:fs'
import { resolve, basename } from 'node:path'
import { execFileSync } from 'node:child_process'
import { deepStrictEqual } from 'node:assert'
import { cpus, tmpdir } from 'node:os'

const server = createServer((req,res)=>{
  if (req.url==='/lens/') {
    res.setHeader('content-type','text/html')
    res.end('<input type=file multiple>')
  } else if (['worker.js','reader.wasm','index.js','schema.js'].includes(basename(req.url))) {
    res.setHeader('content-type',req.url.endsWith('wasm')?'application/wasm':'text/javascript')
    res.end(readFileSync('dist/'+basename(req.url)))
  } else {res.writeHead(404).end()}
})
await new Promise(ok=>server.listen(0,'127.0.0.1',ok))
const browser = await chromium.launch({executablePath:process.env.CHROMIUM})
try {
  const page = await browser.newPage()
  const traffic=[]
  page.on('request',req=>traffic.push(req.method()+' '+new URL(req.url()).pathname))
  await page.goto('http://127.0.0.1:'+server.address().port+'/lens/')
  const run=async (files,names)=>{
    await page.locator('input').setInputFiles(files)
    return await page.evaluate(async names => {
      const {identify}=await import('./index.js')
      const input=Array.from(document.querySelector('input').files,(file,i)=>({file,path:names[i]}))
      const start=performance.now()
      let peakWasmBytes
      const report=await identify(input,{worker:'./worker.js',wasm:'./reader.wasm',onMemory:n=>peakWasmBytes=n})
      return {ms:performance.now()-start, report, peakWasmBytes}
    },names)
  }
  console.log(JSON.stringify({cpu:cpus()[0].model,chrome:browser.version()}))
  const root=resolve('../fixtures/inputs')
  const cases=readdirSync(root).map(f=>resolve(root,f))
  if(process.argv[2]) cases.unshift(resolve(process.argv[2]))
  for(const path of cases){
    const single=statSync(path).isFile()
    const names=single?[basename(path)]:readdirSync(path,{recursive:true}).sort().filter(f=>statSync(resolve(path,f)).isFile())
    const files=single?[path]:names.map(f=>resolve(path,f))
    const result=await run(files,names)
    const native=JSON.parse(execFileSync('python',['-c',`import json,sys
from molalens.probe import identify
from pathlib import Path
paths=list(map(Path,sys.argv[2:]))
base=Path(sys.argv[1])
def read(i,start,n):
 with paths[i].open("rb") as f:
  f.seek(start)
  return f.read(n)
print(json.dumps(identify([(p.relative_to(base).as_posix(),p.stat().st_size) for p in paths],read)))`,single?resolve(path,'..'):path,...files],{env:{...process.env,PYTHONPATH:'../python/molalens'}}))
    deepStrictEqual(result.report,native)
    const warm=[]
    if(native.source.size_bytes>4e9)for(let i=0;i<5;i++)warm.push((await run(files,names)).ms)
    console.log(JSON.stringify({file:basename(path),ms:result.ms,peakWasmBytes:result.peakWasmBytes,warm,bytes:native.source.size_bytes,rows:native.structure.rows,coverage:native.coverage.identify}))
  }
  const before=resolve(root,'before.safetensors'), after=resolve(root,'after.safetensors')
  await page.locator('input').setInputFiles([before,after])
  const python=JSON.parse(execFileSync('python',['-c',`import json,sys
import molalens as lens
from pathlib import Path
p=Path(sys.argv[1]).parent
left=lens.inspect(sys.argv[1])
pairs=[(lens.inspect(p/model),lens.inspect(p/data)) for model,data in [('trees.json','tiny.tsv'),('tiny.onnx','tiny.parquet'),('hf','chat.jsonl')]]
m,d = pairs[0]
for columns in (["x","y"],["y","x"],[]):
 pairs.append(({**m,"spec":{"input_modality":"tabular","columns":columns},"checks":[]},
               {**d,"spec":{"modalities":["tabular"],"fields":["x","y"]},"checks":[]}))
print(json.dumps(dict(pairs=pairs,checks=[lens.check(*pair) for pair in pairs],layers=left['structure']['layers'],diff=lens.diff(*sys.argv[1:]))))`,before,after],{env:{...process.env,PYTHONPATH:'../python/molalens'}}))
  const results=await page.evaluate(async pairs=>{
    const lens=await import('./index.js')
    const assets={worker:'./worker.js',wasm:'./reader.wasm'}
    const [a,b]=Array.from(document.querySelector('input').files,file=>({file,path:file.name}))
    const stats=await lens.measure(a,assets)
    const changes=await lens.diff(a,b,assets)
    const checks=await Promise.all(pairs.map(([model,dataset])=>lens.check(model,dataset,assets)))
    const cancel=new AbortController()
    cancel.abort()
    let aborted=false
    try {await lens.measure(b,assets,cancel.signal)} catch(e){aborted=e.name==='AbortError'}
    return {stats,changes,checks,aborted}
  },python.pairs)
  deepStrictEqual(results.checks.slice(-3).map(r=>r.status),['pass','warning','unknown'])
  deepStrictEqual(results.changes,python.diff)
  deepStrictEqual(results.checks,python.checks)
  deepStrictEqual(results.stats.layers,python.layers.map(({id,share,...row})=>row))
  deepStrictEqual(results.aborted,true)
  console.log(JSON.stringify({native_match:{checks:results.checks.map(r=>r.status),layers:results.stats.layers.length,diff:results.changes.stats,bytes:results.stats.value_bytes,reads:results.stats.reads,abort:results.aborted}}))

  for(const name of ['tiny.onnx','torch.pt','legacy.bin','tiny.gguf']){
    const file=resolve(root,name)
    const expected=JSON.parse(execFileSync('python',['-c',`import json,sys,molalens
r=molalens.inspect(sys.argv[1])
print(json.dumps({"layers":r["structure"]["layers"], "diff":molalens.diff(sys.argv[1],sys.argv[1])}))`,file]))
    await page.locator('input').setInputFiles(file)
    const result=await page.evaluate(async ()=>{
      const {measure,diff}=await import('./index.js')
      const file=document.querySelector('input').files[0]
      const source={file,path:file.name}
      const assets={worker:'./worker.js',wasm:'./reader.wasm'}
      return {metrics:await measure(source,assets),diff:await diff(source,source,assets)}
    })
    deepStrictEqual(result.metrics.layers.map(l=>l.stats),expected.layers.map(l=>l.stats))
    if(!result.metrics.layers.some(l=>l.stats)) throw Error('Expected measurable tensors in '+name)
    deepStrictEqual(result.diff,expected.diff)
    console.log(JSON.stringify({checkpoint:name,bytes:result.metrics.value_bytes,reads:result.metrics.reads,native_stats:true,native_diff:true}))
  }
  const folder=mkdtempSync(resolve(tmpdir(),'lens-ranges-'))
  const large=resolve(folder,'sparse.safetensors')
  try {
    execFileSync('python',['-c',`import json,sys,struct
span=2**32
header=json.dumps(dict(a=dict(dtype="F32",shape=[span//4],data_offsets=[0,span]),
                       b=dict(dtype="F32",shape=[2],data_offsets=[span,span+8]))).encode()
header+=b" "*(-len(header)%8)
with open(sys.argv[1],"xb") as f:
 f.write(struct.pack("<Q",len(header))+header)
 f.seek(span,1)
 f.write(struct.pack("<ff",1,3))`,large])
    await page.locator('input').setInputFiles(large)
    const sparse=await page.evaluate(async ()=>{
      const {measure}=await import('./index.js')
      const file=document.querySelector('input').files[0]
      const {layers,value_bytes,reads}=await measure({file,path:file.name},{worker:'./worker.js',wasm:'./reader.wasm'})
      return {size:file.size,tail:layers.find(r=>r.name==='b').stats.mean,value_bytes,reads}
    })
    deepStrictEqual(sparse.tail,2)
    if(sparse.value_bytes>48*1024*1024||sparse.reads>2048) throw Error('Read budget exceeded')
    console.log(JSON.stringify({sparse}))
  } finally {
    unlinkSync(large)
    rmdirSync(folder)
  }

  const budget = await page.evaluate(async () => {
    const {identify}=await import('./index.js')
    const footer = new Uint8Array(8)
    new DataView(footer.buffer).setUint32(0, 5*1024*1024,true)
    footer.set(new TextEncoder().encode('PAR1'),4)
    const file = new File(['PAR1',new Uint8Array(5*1024*1024),footer],'large.parquet')
    try {await identify([{file,path:file.name}],{worker:'./worker.js',wasm:'./reader.wasm'})}
    catch(e){return e.message}
  })
  if(!budget?.includes('4 MiB')) throw Error('Expected footer limit, got '+budget)
  console.log(JSON.stringify({budget}))
  console.log(JSON.stringify({requests:[...new Set(traffic)]}))
} finally {
  await browser.close()
  server.close()
}
