import { chromium } from 'playwright'
import { createServer } from 'node:http'
import { readFileSync, readdirSync, statSync } from 'node:fs'
import { resolve, basename } from 'node:path'
import { execFileSync } from 'node:child_process'
import { deepStrictEqual } from 'node:assert'
import { cpus } from 'node:os'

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
  const run=async files=>{
    await page.locator('input').setInputFiles(files)
    return await page.evaluate(async () => {
      const {identify}=await import('./index.js')
      const input=Array.from(document.querySelector('input').files,file=>({file,path:file.name}))
      const start=performance.now()
      let peakWasmBytes
      const report=await identify(input,{worker:'./worker.js',wasm:'./reader.wasm',onMemory:n=>peakWasmBytes=n})
      return {ms:performance.now()-start, report, peakWasmBytes}
    })
  }
  console.log(JSON.stringify({cpu:cpus()[0].model,chrome:browser.version()}))
  const root=resolve('../fixtures/inputs')
  const cases=readdirSync(root).map(f=>resolve(root,f)).filter(p=>statSync(p).isFile())
  cases.push(resolve(root,'hf'))
  if(process.argv[2]) cases.unshift(resolve(process.argv[2]))
  for(const path of cases){
    const files=statSync(path).isFile()?[path]:readdirSync(path).sort().map(f=>resolve(path,f))
    const result=await run(files)
    const native=JSON.parse(execFileSync('python',['-c',`import json,sys
from molalens.probe import identify
from pathlib import Path
paths=list(map(Path,sys.argv[1:]))
def read(i,start,n):
 with paths[i].open("rb") as f:
  f.seek(start)
  return f.read(n)
print(json.dumps(identify([(p.name,p.stat().st_size) for p in paths],read)))`,...files],{env:{...process.env,PYTHONPATH:'../python/molalens'}}))
    deepStrictEqual(result.report,native)
    const warm=[]
    if(native.source.size_bytes>4e9)for(let i=0;i<5;i++)warm.push((await run(files)).ms)
    console.log(JSON.stringify({file:basename(path),ms:result.ms,peakWasmBytes:result.peakWasmBytes,warm,bytes:native.source.size_bytes,rows:native.structure.rows,coverage:native.coverage.identify}))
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
