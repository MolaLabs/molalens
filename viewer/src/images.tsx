import { useEffect, useRef, useState } from 'react';
import {
  Choose,
  Facts,
  Search,
  WindowList,
  fmt,
  imageUrl,
  list,
  matches,
  num,
  obj,
  save,
  str,
  strings,
  unique,
  type Data,
  type Layers,
  type PanelProps,
} from './core';

const initial: Layers = {
  truth: true,
  predictions: true,
  masks: true,
  confidence: 0.5,
  hidden: [],
  types: [],
};
const annotations = (row: Data) => list(row.annotations);
const leaf = (row: Data) => str(row.path).split('/').at(-1);
const toggle = (a: string[], v: string) =>
  a.includes(v) ? a.filter((x) => x !== v) : [...a, v];

export function Overlay({
  row,
  layers = initial,
  source,
  thumbnail,
  onPreview,
  large = false,
}: {
  row: Data;
  layers?: Layers;
  source?: string;
  thumbnail?: PanelProps['thumbnail'];
  onPreview?: (url?: string) => void;
  large?: boolean;
}) {
  const w = num(row.width),
    h = num(row.height),
    path = str(row.path),
    inline = source || imageUrl(row.thumbnail);
  const [preview, setPreview] = useState<{ path: string; url?: string }>();
  const load = !inline && path && w > 0 && h > 0 ? thumbnail : undefined;
  useEffect(() => {
    if (!load) return;
    const controller = new AbortController();
    let objectURL: string | undefined;
    Promise.resolve()
      .then<string | Blob>(() => load(path, controller.signal))
      .then((result) => {
        if (controller.signal.aborted) return;
        if (typeof result === 'string') setPreview({ path, url: result });
        else {
          objectURL = URL.createObjectURL(result);
          setPreview({ path, url: objectURL });
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) setPreview({ path });
      });
    return () => {
      controller.abort();
      if (objectURL) URL.revokeObjectURL(objectURL);
    };
  }, [load, path]);
  const url =
    inline || (load && preview?.path === path ? preview.url : undefined);
  useEffect(() => {
    if (!onPreview) return;
    onPreview(url);
    return () => onPreview(undefined);
  }, [url, onPreview]);
  if (!url && load)
    return (
      <div className="lv-missing">
        {preview?.path === path ? 'Preview unavailable' : 'Loading…'}
      </div>
    );
  if (!url)
    return (
      <div className="lv-missing">
        {strings(row.issues).join(' · ') || 'No embedded thumbnail'}
      </div>
    );
  if (w <= 0 || h <= 0)
    return <img loading="lazy" src={url} alt={str(row.path)} />;
  return (
    <svg viewBox={'0 0 ' + w + ' ' + h} role="img" aria-label={str(row.path)}>
      <image
        width={w}
        height={h}
        href={url}
        preserveAspectRatio="none"
        onError={() => setPreview({ path })}
      />
      {annotations(row).map((a, i) => {
        const predicted = a.model_version != null || a.score != null,
          geom = obj(a.geometry),
          mask = imageUrl(geom.mask),
          box = geom.bbox,
          poly = geom.polygon;
        if (
          (predicted
            ? !layers.predictions || num(a.score) < layers.confidence
            : !layers.truth) ||
          layers.hidden.includes(str(a.label)) ||
          layers.types.includes(str(a.type))
        )
          return null;
        const stroke = predicted ? '#ffac1c' : '#2ad8a4',
          font = w / 58;
        const style = {
          stroke,
          strokeWidth: 1.75,
          strokeDasharray: predicted ? '6 4' : undefined,
          fill: 'none',
          vectorEffect: 'non-scaling-stroke',
        };
        if (mask && layers.masks)
          return (
            <image key={i} href={mask} width={w} height={h} opacity={0.45} />
          );
        if (Array.isArray(poly) && poly.every(Number.isFinite) && layers.masks)
          return (
            <polygon
              key={i}
              {...style}
              points={poly.join(' ')}
              fill={stroke}
              fillOpacity={0.26}
            />
          );
        if (
          !Array.isArray(box) ||
          box.length !== 4 ||
          !box.every(Number.isFinite)
        )
          return null;
        const [x, y, width, height] = box;
        const label = str(a.label) + (predicted ? ' ' + fmt(a.score) : '');
        const top = Math.max(
          0,
          Math.min(h - font * 1.35, predicted ? y + height : y - font * 1.35),
        );
        return (
          <g key={i}>
            <rect {...style} x={x} y={y} width={width} height={height} />
            {large && (
              <>
                <rect
                  x={x}
                  y={top}
                  width={font * (label.length * 0.65 + 1)}
                  height={font * 1.35}
                  fill={stroke}
                />
                <text
                  x={x + font * 0.3}
                  y={top + font}
                  fontSize={font}
                  fontWeight={650}
                  fill="#111"
                >
                  {label}
                </text>
              </>
            )}
          </g>
        );
      })}
    </svg>
  );
}

export function SampleInspector({
  row,
  onFile,
}: {
  row: Data;
  onFile?: PanelProps['onFile'];
}) {
  return (
    <div className="lv-card">
      <div className="lv-tools">
        <h2>{obj(row.locator).row != null ? 'Source record' : 'Sample'}</h2>
        <button onClick={() => navigator.clipboard.writeText(str(row.path))}>
          Copy path
        </button>
      </div>
      <code>{fmt(row.path)}</code>
      <Facts
        items={{
          ...Object.fromEntries(
            Object.entries(obj(row.locator)).map(([k, v]) => [
              k === 'row' ? 'Source row' : k,
              v,
            ]),
          ),
          Split: str(row.split) || undefined,
          Resolution: row.width
            ? fmt(row.width) + ' × ' + fmt(row.height)
            : undefined,
          Classes: strings(row.labels).join(', ') || undefined,
          Annotations: annotations(row).length || undefined,
          Issues: strings(row.issues).join(', ') || undefined,
        }}
      />
      {onFile ? (
        <>
          <button
            className="lv-link"
            onClick={() => onFile(str(row.path), obj(row.locator))}
          >
            Show in Files →
          </button>
          {strings(row.related).map((p) => (
            <button key={p} className="lv-link" onClick={() => onFile(p)}>
              {p}
            </button>
          ))}
        </>
      ) : null}
    </div>
  );
}
function LayerOptions({
  rows,
  layers,
  change,
}: {
  rows: Data[];
  layers: Layers;
  change: (l: Layers) => void;
}) {
  const [q, setQ] = useState('');
  const labels = unique(
    rows.flatMap((r) => annotations(r).map((a) => str(a.label))),
  );
  const types = unique(
    rows.flatMap((r) => annotations(r).map((a) => str(a.type))),
  );
  const patch = (s: Partial<Layers>) => change({ ...layers, ...s });
  return (
    <div className="lv-card">
      <div className="lv-tools">
        <h2>Layers</h2>
        <small>Display only</small>
      </div>
      {(['truth', 'masks', 'predictions'] as const).map((k, i) => (
        <label key={k}>
          <input
            type="checkbox"
            checked={layers[k]}
            onChange={() => patch({ [k]: !layers[k] })}
          />
          {['Ground truth', 'Masks and polygons', 'Predictions'][i]}
        </label>
      ))}
      {layers.predictions && (
        <>
          <div className="lv-tools">
            <span>Min. confidence</span>
            {layers.confidence.toFixed(2)}
          </div>
          <input
            aria-label="Min. confidence"
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={layers.confidence}
            onChange={(e) => patch({ confidence: +e.target.value })}
          />
        </>
      )}
      <details>
        <summary>Visible classes and annotations</summary>
        <Search placeholder="Find overlays" value={q} change={setQ} />
        {types
          .filter((t) => matches(t, q))
          .map((t) => (
            <label key={t}>
              <input
                type="checkbox"
                checked={!layers.types.includes(t)}
                onChange={() => patch({ types: toggle(layers.types, t) })}
              />
              {t}
            </label>
          ))}
        {labels
          .filter((t) => matches(t, q))
          .map((t) => (
            <label key={'label' + t}>
              <input
                type="checkbox"
                checked={!layers.hidden.includes(t)}
                onChange={() => patch({ hidden: toggle(layers.hidden, t) })}
              />
              {t}
            </label>
          ))}
      </details>
    </div>
  );
}

function download(source: string) {
  const image = new Image();
  image.onload = () => {
    const canvas = document.createElement('canvas');
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    canvas.getContext('2d')!.drawImage(image, 0, 0);
    canvas.toBlob((blob) => blob && save(blob, 'image.png'));
  };
  image.src = source;
}
type Inspection = PanelProps & {
  rows: Data[];
  revision?: string;
  loading?: boolean;
};
function Leakage({
  rows,
  state,
  report,
  revision,
  loading,
  page,
  thumbnail,
  update,
  onFile,
}: Inspection) {
  const view = state.leakage!;
  const groups = new Map<string, Data[]>();
  for (const row of rows) {
    const hash = str(row.hash);
    if (!/^[a-f0-9]{64}$/i.test(hash)) continue;
    if (!groups.has(hash)) groups.set(hash, []);
    groups.get(hash)!.push(row);
  }
  const pairs = [...groups];
  const index = Math.max(
    0,
    pairs.findIndex(([hash]) => hash === view.hash),
  );
  const hash = pairs[index]?.[0];
  const local = report.previews.filter((row) => row.hash === hash);
  const [detail, setDetail] = useState<{
    hash: string;
    rows: Data[];
    count: number;
  }>();
  const [error, setError] = useState('');
  useEffect(() => {
    setError('');
    setDetail(undefined);
    if (!page || !hash || !revision) return;
    const controller = new AbortController();
    const { signal } = controller;
    async function readGroup() {
      const query = { hash, revision, sort: 'split', limit: 64 };
      const first = await page!(query, signal);
      if (signal.aborted) return;
      const found = [...first.items];
      if (first.next) {
        // A long block of one split can span several windows.
        const last = await page!({ ...query, descending: true }, signal);
        if (signal.aborted) return;
        const seen = new Set(found.map((r) => r.id));
        found.push(...last.items.filter((r) => !seen.has(r.id)));
      }
      setDetail({ hash, rows: found, count: first.count });
    }
    void readGroup().catch((e) => {
      if (!signal.aborted) setError(String(e));
    });
    return () => controller.abort();
  }, [page, revision, hash]);
  const group = page
    ? detail?.hash === hash
      ? detail
      : undefined
    : { hash, rows: local, count: local.length };
  const items = new Map((group?.rows ?? []).map((r) => [r.id, r]));
  for (const row of pairs[index]?.[1] ?? []) items.set(row.id, row);
  const candidates = [...items.values()].filter((r) => !!str(r.split));
  const left =
    items.get(view.left) ??
    pairs[index]?.[1].find((r) => !!str(r.split)) ??
    candidates[0];
  const alternate = candidates.filter((r) => r.split !== left?.split);
  const right = alternate.find((r) => r.id === view.right) ?? alternate[0];
  function choose(i: number) {
    if (pairs[i])
      update({
        leakage: {
          ...view,
          hash: pairs[i][0],
          left: undefined,
          right: undefined,
        },
      });
  }
  function preview(row: Data, side: 'left' | 'right', options: Data[]) {
    return (
      <div>
        <div className="lv-tools">
          <b>{fmt(row.split)}</b>
          {options.length > 1 && (
            <select
              aria-label={side === 'left' ? 'First path' : 'Second path'}
              value={str(row.id)}
              onChange={(event) =>
                update({
                  leakage: { ...view, hash, [side]: event.target.value },
                })
              }
            >
              {options.map((r) => (
                <option key={str(r.id)} value={str(r.id)}>
                  {fmt(r.path)}
                </option>
              ))}
            </select>
          )}
        </div>
        <Overlay row={row} layers={state.overlays} thumbnail={thumbnail} />
        <SampleInspector row={row} onFile={onFile} />
        <button
          onClick={() =>
            update({
              query: { path_filter: str(row.path) },
              selection: str(row.id),
              scroll: 0,
              focus: true,
            })
          }
        >
          Focus this image
        </button>
      </div>
    );
  }
  if (!pairs.length)
    return loading ? null : <p>No affected images in this scope</p>;
  return (
    <div className="lv-leak">
      <div className="lv-card lv-list">
        <div className="lv-tools lv-pad">
          <b>
            {fmt(pairs.length)} {pairs.length === 1 ? 'hash' : 'hashes'} in this
            window
          </b>
        </div>
        <WindowList
          count={pairs.length}
          height={50}
          scroll={view.scroll ?? 0}
          onScroll={(scroll) => update({ leakage: { ...view, scroll } })}
          render={(i) => {
            const [digest, files] = pairs[i];
            return (
              <button
                className="lv-row lv-path"
                title={str(files[0].path)}
                aria-pressed={i === index}
                onClick={() => choose(i)}
              >
                <code>{str(files[0].path).split('/').slice(-2).join('/')}</code>
                <small>{digest.slice(0, 12)}</small>
              </button>
            );
          }}
        />
      </div>
      <div className="lv-card">
        <div className="lv-tools">
          <h2>Same image in two splits</h2>
          <button
            aria-label="Previous group"
            disabled={index === 0}
            onClick={() => choose(index - 1)}
          >
            ‹
          </button>
          {index + 1} of {pairs.length}
          <button
            aria-label="Next group"
            disabled={index + 1 >= pairs.length}
            onClick={() => choose(index + 1)}
          >
            ›
          </button>
        </div>
        <div className="lv-tools">
          <code>SHA-256 · {hash}</code>
          <button onClick={() => navigator.clipboard.writeText(hash)}>
            Copy hash
          </button>
        </div>
        {error ? (
          <p role="alert">{error}</p>
        ) : !group ? (
          <p>Loading matching paths…</p>
        ) : left && right ? (
          <>
            <p>
              {fmt(group.count)} images with identical content ·{' '}
              {page ? 'all indexed splits' : 'embedded sample'}
              {group.count > items.size
                ? ' · first and last windows plus current matches shown'
                : ''}
            </p>
            <div className="lv-duo">
              {preview(left, 'left', candidates)}
              {preview(right, 'right', alternate)}
            </div>
            <p>
              The same bytes appear in different splits. Remove the overlap
              before evaluating.
            </p>
          </>
        ) : (
          <p>
            No second split for this hash in the{' '}
            {page ? 'index' : 'embedded sample'}.
          </p>
        )}
      </div>
    </div>
  );
}

export function Images(props: Inspection & { row?: Data }) {
  const { rows, row, state, update, onFile, fullImage } = props;
  const zoom = state.zoom ?? 1;
  const leak = !!state.leakage;
  const [preview, setPreview] = useState<string>();
  const [full, setFull] = useState(''),
    [details, setDetails] = useState(false);
  const layers = state.overlays ?? initial;
  const focus = state.focus === true;
  const [wide, setWide] = useState(3);
  const grid = useRef<HTMLDivElement>(null);
  const index = row ? rows.indexOf(row) : -1;
  const density = state.density ?? 3;
  useEffect(() => {
    const node = grid.current;
    if (!node) return;
    const observer = new ResizeObserver(([entry]) =>
      setWide(Math.max(1, Math.floor(entry.contentRect.width / 170))),
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [focus, leak, !!row]);
  function select(i: number) {
    if (rows[i]) {
      update({ selection: str(rows[i].id), zoom: 1 });
      setFull('');
    }
  }
  const [original, setOriginal] = useState<{ id: string; src: string }>();
  const [failure, setFailure] = useState('');
  const image =
    full && row && full === row.id && focus && !leak
      ? str(row.path)
      : undefined;
  useEffect(() => {
    setOriginal(undefined);
    setFailure('');
    if (!fullImage || !image) return;
    const controller = new AbortController();
    let url: string | undefined;
    Promise.resolve(fullImage(image, controller.signal))
      .then((result) => {
        if (controller.signal.aborted) return;
        if (typeof result === 'string') setOriginal({ id: full, src: result });
        else {
          url = URL.createObjectURL(result);
          setOriginal({ id: full, src: url });
        }
      })
      .catch((error) => {
        if (!controller.signal.aborted)
          setFailure(
            error instanceof Error
              ? error.message
              : 'Original image unavailable.',
          );
      });
    return () => {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [full, image, fullImage]);
  const loaded = original && original.id === row?.id && original.id === full;
  const src = loaded ? original.src : imageUrl(row?.thumbnail);
  const cols = Math.min(wide, density),
    height = 520 / density + 52;
  return (
    <>
      <div className="lv-tools">
        <b>
          {fmt(rows.length)} {rows.length === 1 ? 'image' : 'images'} in this
          window
        </b>
        <button
          aria-pressed={leak}
          onClick={() =>
            update({
              leakage: leak
                ? undefined
                : { query: { sort: 'path' }, hash: str(row?.hash) },
            })
          }
        >
          Split leakage
        </button>
        {!leak && (
          <Choose
            label="Density"
            items={['Small', 'Medium', 'Large']}
            value={['Large', 'Medium', 'Small'][density - 2]}
            change={(v) => update({ density: { Small: 4, Large: 2 }[v] ?? 3 })}
          />
        )}
        <button
          aria-pressed={!focus && !leak}
          onClick={() => {
            update({ focus: false, leakage: undefined });
          }}
        >
          Grid
        </button>
        {!leak && (
          <button
            aria-pressed={focus && !leak}
            disabled={!row}
            onClick={() => {
              update({ focus: true, leakage: undefined });
            }}
          >
            Focus
          </button>
        )}
      </div>
      {leak ? (
        <Leakage {...props} />
      ) : (
        <div
          className={'lv-pair lv-images' + (details ? ' lv-detail' : '')}
          tabIndex={0}
          onKeyDown={(e) => {
            if (
              e.target instanceof HTMLInputElement ||
              e.target instanceof HTMLSelectElement
            )
              return;
            const d = (
              {
                ArrowLeft: -1,
                ArrowRight: 1,
                ArrowUp: focus ? -1 : -cols,
                ArrowDown: focus ? 1 : cols,
              } as Record<string, number>
            )[e.key];
            if (d) {
              e.preventDefault();
              select(index + d);
              const node = grid.current?.querySelector('.lv-window');
              if (node && !focus) {
                const y = Math.floor((index + d) / cols) * height;
                if (
                  y < node.scrollTop ||
                  y + height > node.scrollTop + node.clientHeight
                )
                  node.scrollTop = y;
              }
            }
            if (e.key === 'Escape') {
              setDetails(false);
              update({ focus: false });
            }
            if (e.key === 'Enter' && e.target === e.currentTarget)
              update({ focus: true });
          }}
        >
          <div ref={grid}>
            {focus && row ? (
              <>
                <div className="lv-tools">
                  <code>{leaf(row)}</code>
                  <button
                    disabled={index <= 0}
                    onClick={() => select(index - 1)}
                  >
                    ‹
                  </button>
                  {index + 1} / {rows.length}
                  <button
                    disabled={index >= rows.length - 1}
                    onClick={() => select(index + 1)}
                  >
                    ›
                  </button>
                  <button
                    disabled={zoom <= 1}
                    onClick={() => update({ zoom: zoom / 2 })}
                  >
                    −
                  </button>
                  <button
                    disabled={zoom >= 8}
                    onClick={() => update({ zoom: zoom * 2 })}
                  >
                    +
                  </button>
                  <button
                    disabled={!preview}
                    onClick={() => preview && download(preview)}
                  >
                    PNG ↓
                  </button>
                  <button
                    title={
                      !fullImage ? 'Requires the original source' : undefined
                    }
                    disabled={!fullImage}
                    onClick={() => setFull(image ? '' : str(row.id))}
                  >
                    {loaded
                      ? 'Thumbnail'
                      : image
                        ? 'Cancel'
                        : 'Full resolution'}
                  </button>
                </div>
                {failure && (
                  <div role="alert" className="lv-notice">
                    {failure}
                  </div>
                )}
                <div className="lv-focus">
                  <div style={{ width: zoom * 100 + '%' }}>
                    <Overlay
                      row={row}
                      layers={layers}
                      source={src}
                      onPreview={setPreview}
                      thumbnail={props.thumbnail}
                      large
                    />
                  </div>
                </div>
                <div className="lv-film">
                  {rows
                    .slice(Math.max(index - 3, 0), Math.max(index - 3, 0) + 7)
                    .map((r) => (
                      <button
                        key={str(r.id)}
                        aria-pressed={row === r}
                        onClick={() => select(rows.indexOf(r))}
                      >
                        <Overlay
                          row={r}
                          layers={layers}
                          thumbnail={props.thumbnail}
                        />
                      </button>
                    ))}
                </div>
              </>
            ) : (
              <WindowList
                count={rows.length}
                columns={cols}
                height={height}
                scroll={state.scroll}
                onScroll={(scroll) => update({ scroll })}
                render={(i) => (
                  <button
                    className="lv-tile"
                    title={str(rows[i].path)}
                    aria-pressed={rows[i] === row}
                    onClick={() => select(i)}
                    onDoubleClick={() =>
                      update({
                        selection: str(rows[i].id),
                        focus: true,
                        zoom: 1,
                      })
                    }
                  >
                    <Overlay
                      row={rows[i]}
                      layers={layers}
                      thumbnail={props.thumbnail}
                    />
                    <span>
                      <code>{leaf(rows[i])}</code>
                      <small>{fmt(rows[i].split)}</small>
                    </span>
                  </button>
                )}
              />
            )}
          </div>
          {row && (
            <>
              <div className="lv-compact lv-tools">
                <code>{leaf(row)}</code>
                <button onClick={() => setDetails(!details)}>
                  {details ? 'Back' : 'Details'}
                </button>
                {onFile && (
                  <button
                    onClick={() => onFile(str(row.path), obj(row.locator))}
                  >
                    Show in Files →
                  </button>
                )}
              </div>
              <div className="lv-pane">
                <SampleInspector row={row} onFile={onFile} />
                <LayerOptions
                  rows={rows}
                  layers={layers}
                  change={(overlays) => update({ overlays })}
                />
              </div>
            </>
          )}
        </div>
      )}
    </>
  );
}
