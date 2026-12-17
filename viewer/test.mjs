import { chromium } from 'playwright';
import { spawn } from 'node:child_process';
import { readFile, mkdir, mkdtemp, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { once } from 'node:events';
import assert from 'node:assert/strict';
import { exportReport } from './dist/index.js';

const folder =
  process.env.LENS_SHOTS || (await mkdtemp(resolve(tmpdir(), 'lens-shots-')));
await mkdir(folder, { recursive: true });
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM });
const errors = [];
async function setup(offline = false) {
  const page = await browser.newPage({
    viewport: { width: 1360, height: 940 },
    offline,
  });
  page.setDefaultTimeout(5000);
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text());
  });
  if (offline)
    page.on('request', (req) => {
      if (!req.url().startsWith('file:')) errors.push('Unexpected request');
    });
  return page;
}
const cli = process.env.LENS_BIN || resolve('../.venv/bin/lens');
const root = resolve('../fixtures/inputs');
const server = spawn(cli, ['view', '--no-browser', '--root', root], {
  stdio: ['ignore', 'pipe', 'inherit'],
  env: { ...process.env, PYTHONPATH: resolve('../python/molalens') },
});
try {
  const url = String((await once(server.stdout, 'data'))[0]).trim();
  const page = await setup();
  async function shot(name) {
    await page.evaluate(() => document.fonts.ready);
    await page.screenshot({ path: resolve(folder, name + '.png') });
    console.log(name);
  }
  const button = (name, p = page) =>
    p.getByRole('button', { name, exact: true });
  async function exportOne(name) {
    await button('Export report').click();
    const [download] = await Promise.all([
      page.waitForEvent('download'),
      button('Download HTML').click(),
    ]);
    const file = resolve(
      await mkdtemp(resolve(tmpdir(), 'lens-export-')),
      name,
    );
    await download.saveAs(file);
    await download.saveAs(resolve(folder, name));
    return file;
  }
  async function downloadable(view, control, expected) {
    const [item] = await Promise.all([
      view.waitForEvent('download'),
      control.click(),
    ]);
    assert.equal(item.suggestedFilename(), expected);
    const bytes = await readFile(await item.path());
    assert.ok(bytes.length > 0);
    if (expected.endsWith('.png'))
      assert.equal(bytes.subarray(1, 4).toString(), 'PNG');
    console.log(expected, bytes.length, 'bytes');
  }
  await page.goto(url);
  await shot('16-lens-empty');
  async function load(path) {
    await button(
      (await button('Open file or folder').count())
        ? 'Open file or folder'
        : '＋ Open file or folder',
    ).click();
    const dialog = page.getByRole('dialog');
    if (path === 'tiny.parquet') {
      await dialog.getByPlaceholder('Filter this folder').fill('TINY.PARQUET');
      await dialog.locator('code').getByText('tiny.parquet', { exact: true }).waitFor();
      assert.equal(await dialog.locator('code').count(), 1);
    }
    await dialog
      .locator('code')
      .getByText(path, { exact: true })
      .or(dialog.locator('code').filter({ hasText: path }))
      .first()
      .click();
    if (path === 'coco') await shot('17-lens-open');
    await button('Open ' + path).click();
    await page.getByRole('heading', { name: path, exact: true }).waitFor();
  }
  await load('coco');
  await page.locator('.lv-tile svg').first().waitFor();
  await page.locator('.lv-tile:has(rect)').first().click();
  await button('Focus').click();
  await button('Full resolution').click();
  await button('Thumbnail').waitFor();
  await shot('19-lens-images');
  const pictures = await exportOne('lens-images.html');
  await button('Grid').click();
  await button('Split leakage').click();
  await page.getByText('Same image in two splits').waitFor();
  await load('tiny.parquet');
  await page.locator('button.lv-column').last().click();
  await button('Log').click();
  await shot('20-lens-tabular');
  const dataset = await exportOne('lens-dataset.html');
  await button('Show matching rows →').click();
  await page.getByText(/matches · indexed records/).waitFor();
  // Substitute the destination only. Use Chromium's temporary origin-private file system.
  await page.evaluate(() => {
    window.showSaveFilePicker = async () =>
      (await navigator.storage.getDirectory()).getFileHandle('matches.csv', {
        create: true,
      });
  });
  async function streamed(rows) {
    await button('All matching CSV ↓').click();
    await page.getByText(rows + ' records saved', { exact: true }).waitFor();
    const text = await page.evaluate(async () =>
      (await (await window.showSaveFilePicker()).getFile()).text(),
    );
    assert.match(text, /^"path","locator","id","hash","split"/);
    assert.equal(text.trim().split('\r\n').length, rows + 1);
    console.log('Streamed', rows, 'matches,', text.length, 'bytes');
  }
  await streamed(20);
  await page.getByRole('button', { name: /^score \[/ }).click();
  await page.getByText(/100 matches · indexed records/).waitFor();
  await streamed(100);
  await button('Spec').click();
  await button('Change').click();
  await page.getByLabel('label', { exact: true }).fill('score');
  await button('Confirm').click();
  await page.getByText('label · confirmed').waitFor();
  await page.getByText(/Class counts and filters describe/).waitFor();
  console.log('Confirmed local label');

  await load('torch.pt');
  await shot('21-lens-model-safe-mode');
  await load('before.safetensors');
  const model = await exportOne('lens-model.html');
  await load('after.safetensors');
  await page
    .getByLabel('Compare with')
    .selectOption({ label: 'before.safetensors' });
  await button('Diff checkpoints').click();
  await page.getByText('Relative L2 distance').waitFor();
  await shot('22-lens-diff');
  await button('‹ Back').click();
  await page.getByLabel('Compare with').selectOption({ label: 'coco' });
  await button('Check compatibility').click();
  await page.locator('.lv-result').first().waitFor();
  await shot('23-lens-check');
  await button('‹ Back').click();
  const file = await exportOne('interactive.html');
  server.kill();
  const offline = await setup(true);
  await offline.goto(pathToFileURL(pictures).href);
  await button('Focus', offline).waitFor();
  assert.ok(await button('Full resolution', offline).isDisabled());
  await downloadable(offline, button('PNG ↓', offline), 'image.png');
  await offline.goto(pathToFileURL(dataset).href);
  await downloadable(offline, button('CSV ↓', offline), 'columns.csv');
  await button('Log', offline).click();
  await downloadable(
    offline,
    offline.getByTitle('Download chart PNG'),
    'distribution.png',
  );
  await button('Show matching rows →', offline).click();
  await offline.getByText(/20 matches · embedded sample/).waitFor();
  await offline.goto(pathToFileURL(model).href);
  await button('Log', offline).click();
  await downloadable(offline, button('CSV ↓', offline), 'layers.csv');
  await offline.goto(pathToFileURL(file).href);
  await offline.getByText('Offline report', { exact: false }).first().waitFor();
  await button('Log', offline).click();
  const input = await page.locator('#lens-data').textContent();
  assert.equal(JSON.parse(input).local, true);
  const report = JSON.parse(
    (await readFile(file, 'utf8'))
      .split('id="lens-data">')[1]
      .split('</script>')[0],
  ).reports[0];
  report.warnings = [
    '</script><script>window.injected=true</script>',
    '/Users/private/secret',
    'https://invalid/path?sig=bad',
  ];
  report.source.api_key = 'secretmarker';
  const html = exportReport(report);
  assert.ok(
    !html.includes('secretmarker') &&
      !html.includes('/Users/private') &&
      !html.includes('sig=bad'),
  );
  const exported = resolve(folder, 'export.html');
  await writeFile(exported, html);
  await offline.goto(pathToFileURL(exported).href);
  assert.equal(await offline.evaluate(() => window.injected), undefined);
  await button('Checks', offline).click();
  assert.deepEqual(errors, []);
  console.log('Local, offline and package export passed');
} finally {
  server.kill();
  await browser.close();
}
