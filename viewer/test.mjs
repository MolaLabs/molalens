import { chromium } from 'playwright';
import { spawn } from 'node:child_process';
import { readFile, mkdir, mkdtemp, writeFile, cp } from 'node:fs/promises';
import { crc32 } from 'node:zlib';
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
  page.setDefaultTimeout(12000);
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
const root = await mkdtemp(resolve(tmpdir(), 'lens-viewer-inputs-'));
await cp(resolve('../fixtures/inputs'), root, { recursive: true });

const start = (...files) =>
  spawn(cli, ['view', '--no-browser', '--root', root, ...files], {
    stdio: ['ignore', 'pipe', 'inherit'],
    env: { ...process.env, PYTHONPATH: resolve('../python/molalens') },
  });
const server = start();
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
      await dialog
        .locator('code')
        .getByText('tiny.parquet', { exact: true })
        .waitFor();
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
  await button('Checks').click();
  const leakCheck = page
    .locator('.lv-result')
    .filter({ hasText: 'split leakage' });
  await leakCheck.getByText(/3 of 4 records.+Partial/).waitFor();
  await button('Compare splits →').click();
  await page.getByText('Same image in two splits').waitFor();
  await page.locator('.lv-duo .lv-card').nth(1).waitFor();
  await button('Checks').click();
  await page
    .locator('.lv-result')
    .filter({ hasText: 'missing file' })
    .getByRole('button')
    .click();
  await page.getByText(/^1 match · indexed/).waitFor();
  assert.equal(
    await page.getByRole('combobox', { name: 'Issues' }).inputValue(),
    'missing file',
  );
  console.log(
    'Partial duplicate check, split comparison and missing file evidence',
  );
  await load('tiny.parquet');
  await page.locator('button.lv-column').last().click();
  await button('Log').click();
  await shot('20-lens-tabular');
  const dataset = await exportOne('lens-dataset.html');
  // Substitute the destination only. Use Chromium's temporary origin-private file system.
  await page.evaluate(() => {
    window.showSaveFilePicker = async () =>
      (await navigator.storage.getDirectory()).getFileHandle('matches.csv', {
        create: true,
      });
  });
  await page.locator('.lv-bars button').first().focus();
  await button('Show matching rows →').press('Enter');
  await page.getByText(/20 matches · indexed records/).waitFor();
  async function streamed(rows) {
    await page.getByText('Export CSV ▾', { exact: true }).click();
    await button('All matching rows CSV ↓').click();
    await page.getByText(rows + ' records saved', { exact: true }).waitFor();
    const text = await page.evaluate(async () =>
      (await (await window.showSaveFilePicker()).getFile()).text(),
    );
    assert.match(text, /^"path","locator","id","hash","split"/);
    assert.equal(text.trim().split('\r\n').length, rows + 1);
    await page.getByText('Export CSV ▾', { exact: true }).click();
    console.log('Streamed', rows, 'matches,', text.length, 'bytes');
  }
  await streamed(20);
  await page.getByRole('button', { name: /^score \[/ }).click();
  await page.getByText(/100 matches · indexed records/).waitFor();
  await streamed(100);
  await button('Next rows ›').click();
  await page.getByText('Rows 65–100 of 100 matches').waitFor();
  const selectedRow = page.locator('button.lv-row').nth(4);
  await selectedRow.click();
  const selectedId = await page
    .locator('.lv-inspector details code')
    .first()
    .textContent();
  await button('Spec').click();
  await button('Edit').click();
  await page.getByRole('combobox', { name: 'Label column' }).fill('score');
  await page.getByRole('option', { name: 'score', exact: true }).click();
  await button('Save roles').click();
  await page
    .getByText('Spec confirmed. Save the workspace to keep this change.')
    .waitFor();
  await button('Rows').click();
  await page.getByText(/The index changed/).waitFor();
  await page.getByText('Rows 1–64 of 100 matches').waitFor();
  assert.equal(
    await page.locator('.lv-inspector details code').first().textContent(),
    selectedId,
  );
  await button('Show selected record outside this window').click();
  await page.getByText(/^1 match · indexed/).waitFor();
  assert.equal(
    await page.locator('.lv-inspector details code').first().textContent(),
    selectedId,
  );
  console.log(
    'Reindexed confirmed role, reopened stale cursor and retained the selected row',
  );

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
  // Each hash has a training and validation path, deliberately in different pages.
  const source = await readFile(resolve(root, 'coco/train/bus/001.png'));
  const names = Array.from(
    { length: 260 },
    (_, i) => 'item-' + String(i).padStart(3, '0'),
  );
  for (const name of names) {
    const data = Buffer.from('tEXtCaption\0' + name);
    const length = Buffer.alloc(4),
      checksum = Buffer.alloc(4);
    length.writeUInt32BE(data.length - 4);
    checksum.writeUInt32BE(crc32(data));
    const image = Buffer.concat([
      source.subarray(0, -12),
      length,
      data,
      checksum,
      source.subarray(-12),
    ]);
    for (const split of ['train', 'val']) {
      const dir = resolve(root, 'many', split, name);
      await mkdir(dir, { recursive: true });
      await writeFile(resolve(dir, 'same.png'), image);
    }
  }
  await writeFile(
    resolve(root, 'wide.csv'),
    names.join(',') + '\n' + names.map((_, i) => i).join(',') + '\n',
  );
  await load('many');
  await page.getByText(/^520 matches · indexed/).waitFor();
  const tiles = page.locator('.lv-tile');
  const grid = page.locator('.lv-images .lv-window');
  const visibleTiles = await tiles.count();
  assert.ok(visibleTiles > 0 && visibleTiles < 64);
  await page
    .getByRole('combobox', { name: 'Sample ID' })
    .selectOption({ label: 'File name' });
  await page.locator('.lv-tile[title="train/item-000/same.png"]').waitFor();
  await grid.evaluate((node) => (node.scrollTop = 2700));
  const target = page.locator('.lv-tile[title="train/item-036/same.png"]');
  await target.click();
  const top = await grid.evaluate((node) => node.scrollTop);
  await button('Classes').click();
  await page.getByText(/260 indexed classes/).waitFor();
  const findClass = page.getByPlaceholder('Find a class');
  await findClass.fill('item-259');
  await page.getByRole('button', { name: 'item-259', exact: true }).waitFor();
  await button('Samples').click();
  await page
    .locator('.lv-tile[aria-pressed=true][title="train/item-036/same.png"]')
    .waitFor();
  assert.equal(await grid.evaluate((node) => node.scrollTop), top);
  await button('Classes').click();
  assert.equal(await findClass.inputValue(), 'item-259');
  await button('Show images →').click();
  await page.getByText(/^2 matches · indexed/).waitFor();
  await page
    .getByRole('combobox', { name: 'All splits' })
    .selectOption('train');
  await page.getByText(/^1 match · indexed/).waitFor();
  await button('Split leakage').click();
  await page.getByText(/^520 matches · indexed/).waitFor();
  const pair = page.locator('.lv-leak .lv-duo .lv-card');
  await pair.getByText('val/item-000/same.png', { exact: true }).waitFor();
  await button('Next group').click();
  await pair.getByText('train/item-001/same.png', { exact: true }).waitFor();
  await pair.getByText('val/item-001/same.png', { exact: true }).waitFor();
  await shot('leakage-groups');
  await button('Export affected paths ↓').click();
  await page.getByText('520 records saved', { exact: true }).waitFor();
  const paths = await page.evaluate(async () =>
    (await (await window.showSaveFilePicker()).getFile()).text(),
  );
  const lines = paths.trim().split('\r\n');
  assert.equal(lines.length, 521);
  assert.match(lines[0], /^"path","locator","split","hash"/);
  assert.ok(
    lines[1].includes('train/item-000') && lines[520].includes('val/item-259'),
  );
  assert.equal(lines[1].split(',').at(-1), lines[261].split(',').at(-1));
  console.log('Leakage records 520, streamed', paths.length, 'bytes');
  await page.getByPlaceholder('Find by file name or ID').fill('train/item-259');
  await page.getByText(/^1 match · indexed/).waitFor();
  await pair.getByText('val/item-259/same.png', { exact: true }).waitFor();
  await button('Grid').click();
  await page.locator('.lv-tile[title="train/item-259/same.png"]').waitFor();
  await page.setViewportSize({ width: 710, height: 870 });
  await button('Details').click();
  await page
    .getByText('train/item-259/same.png', { exact: true })
    .first()
    .waitFor();
  await button('Back').click();
  await button('Focus').click();
  await button('+').click();
  await button('Classes').click();
  await button('Samples').click();
  await page.locator('.lv-focus svg').waitFor();
  assert.equal(
    await page.locator('.lv-focus > div').evaluate((el) => el.style.width),
    '200%',
  );
  assert.equal(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
    true,
  );
  console.log(
    'Grid nodes',
    visibleTiles,
    'of 64 rows, 520 in index, scroll restored',
    top,
    'narrow zoom 200%',
  );
  await shot('narrow-focus');
  await downloadable(page, button('PNG ↓'), 'image.png');
  await button('Save workspace').click();
  await page.getByText('Workspace saved').waitFor();
  const saved = resolve(root, 'workspace.lens');
  const workspace = JSON.parse(await readFile(saved, 'utf8'));
  assert.equal(workspace.state.query.label, 'item-259');
  assert.equal(workspace.state.query.split, 'train');
  assert.equal(workspace.state.zoom, 2);
  await page.setViewportSize({ width: 1360, height: 940 });
  await load('wide.csv');
  await page.getByText(/260 indexed columns/).waitFor();
  await page.getByPlaceholder('Find a column').fill('item-259');
  await page
    .locator('button.lv-column')
    .getByText('item-259', { exact: true })
    .waitFor();
  await button('Rows').click();
  await button('Columns').click();
  assert.equal(
    await page.getByPlaceholder('Find a column').inputValue(),
    'item-259',
  );
  console.log('Indexed search: class 260 and column 260');
  const header = Object.fromEntries(
    Array.from({ length: 520 }, (_, i) => [
      'weight_' + String(i).padStart(3, '0'),
      { dtype: 'F32', shape: [1], data_offsets: [4 * i, 4 * i + 4] },
    ]),
  );
  const meta = Buffer.from(JSON.stringify(header));
  const bytes = Buffer.alloc(8 + meta.length + 520 * 4);
  bytes.writeBigUInt64LE(BigInt(meta.length));
  meta.copy(bytes, 8);
  bytes.writeFloatLE(Number.NaN, 8 + meta.length + 8);
  await writeFile(resolve(root, 'wide.safetensors'), bytes);
  await load('wide.safetensors');
  await page.getByText(/64 in this window · 520 of 520/).waitFor();
  const layerSearch = page.getByPlaceholder('Find a layer or tensor');
  await layerSearch.fill('weight_519');
  await page.locator('button.lv-layer[title="weight_519"]').click();
  await button('Spec').click();
  await button('Layers').click();
  assert.equal(await layerSearch.inputValue(), 'weight_519');
  await page
    .locator('button.lv-layer[title="weight_519"][aria-pressed=true]')
    .waitFor();
  await button('Checks').click();
  await button('Show affected tensors →').click();
  await page
    .locator('button.lv-layer[title="weight_002"][aria-pressed=true]')
    .waitFor();
  assert.equal(await page.locator('button.lv-layer').count(), 1);
  console.log(
    'Indexed tensor 520, search restoration and nonfinite check evidence',
  );

  const input = await page.locator('#lens-data').textContent();
  assert.equal(JSON.parse(input).local, true);
  await page.close();
  server.kill();
  const restored = start(saved);
  try {
    const reopened = await setup();
    await reopened.goto(
      String((await once(restored.stdout, 'data'))[0]).trim(),
    );
    await reopened
      .locator('.lv-focus svg[aria-label="train/item-259/same.png"]')
      .waitFor();
    assert.equal(
      await reopened
        .locator('.lv-focus > div')
        .evaluate((el) => el.style.width),
      '200%',
    );
    await reopened.close();
    console.log('Reopened workspace with selected class, split and zoom');
  } finally {
    restored.kill();
  }
  const offline = await setup(true);
  await offline.goto(pathToFileURL(pictures).href);
  await button('Focus', offline).waitFor();
  assert.ok(await button('Full resolution', offline).isDisabled());
  await downloadable(offline, button('PNG ↓', offline), 'image.png');
  await button('Split leakage', offline).click();
  await offline
    .locator('.lv-duo .lv-card')
    .getByText('train/bus/001.png', { exact: true })
    .waitFor();
  await downloadable(
    offline,
    button('Export affected paths ↓', offline),
    'leakage.csv',
  );
  await offline
    .getByRole('button', { name: 'Focus this image' })
    .last()
    .click();
  await offline.locator('.lv-focus svg').waitFor();

  await offline.goto(pathToFileURL(dataset).href);
  await downloadable(offline, button('Columns CSV', offline), 'columns.csv');
  await button('Log', offline).click();
  await downloadable(
    offline,
    offline.getByTitle('Download chart PNG'),
    'distribution.png',
  );
  await offline.locator('.lv-bars button').first().focus();
  await button('Show matching rows →', offline).press('Enter');
  await offline.getByText(/20 matches · embedded sample/).waitFor();
  await offline.goto(pathToFileURL(model).href);
  await button('Log', offline).click();
  await downloadable(offline, button('CSV ↓', offline), 'layers.csv');
  await offline.goto(pathToFileURL(file).href);
  await offline.getByText('Offline report', { exact: false }).first().waitFor();
  await button('Log', offline).click();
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
