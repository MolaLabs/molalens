import { build } from 'esbuild';
import { mkdir, readFile, writeFile, copyFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';

const assets = '../python/molalens/molalens/assets';
await mkdir(assets, { recursive: true });
const explorer = '../explorer/dist/';
const font = await readFile(explorer + 'geist.woff2', 'base64');
const css = await readFile('src/style.css', 'utf8');
const style =
  '@font-face{font-family:Geist;src:url(data:font/woff2;base64,' +
  font +
  ');font-weight:100 900}body{margin:0;background:#1c1c1c;color:#eee}' +
  css;
const app = await build({
  entryPoints: ['src/app.tsx'],
  write: false,
  jsx: 'automatic',
  bundle: true,
  minify: true,
  define: { __LENS_TEMPLATE__: 'undefined' },
});
const js = app.outputFiles[0].text;
if (/<\/script/i.test(js)) throw Error('Unescaped script');
const hash = createHash('sha256').update(js).digest('base64');
const icon = Buffer.from(
  '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><rect width="24" height="24" rx="5" fill="#1c1c1c"/><g stroke="#8ebdff" stroke-width="2.5" fill="none"><circle cx="10" cy="10" r="6"/><path d="m14 14 6 6"/></g></svg>',
).toString('base64');
const template =
  '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; script-src \'sha256-' +
  hash +
  "'; style-src 'unsafe-inline'; img-src data: 'self'; font-src data:; connect-src 'self'; base-uri 'none'; form-action 'none'\"><meta name=\"referrer\" content=\"no-referrer\"><title>MolaLens</title>" +
  '<link rel="icon" href="data:image/svg+xml;base64,' + icon + '"><style>' +
  style +
  '</style></head><body><div id="root"></div><script type="application/json" id="lens-data"><!--LENS_DATA--></script><script>' +
  js +
  '</script></body></html>';
if (template.split('<!--LENS_DATA-->').length !== 2)
  throw Error('Invalid template marker');
await writeFile(assets + '/viewer.html', template);
await writeFile('dist/style.css', css);
await build({
  entryPoints: ['src/index.ts'],
  bundle: true,
  format: 'esm',
  outfile: 'dist/index.js',
  external: ['react', 'react-dom'],
  jsx: 'automatic',
  define: { __LENS_TEMPLATE__: JSON.stringify(template) },
});
for (const name of [
  'LICENSE-react',
  'LICENSE-react-dom',
  'LICENSE-scheduler',
  'OFL.txt',
]) {
  await copyFile(explorer + name, assets + '/' + name);
  await copyFile(explorer + name, 'dist/' + name);
}
