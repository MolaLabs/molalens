import { useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import type { Report } from './schema';

export type Data = Record<string, unknown>;
export type Query = {
  collection?: 'examples' | 'columns' | 'classes' | 'layers';
  revision?: string;
  q?: string;
  label?: string;
  split?: string;
  path_filter?: string;
  issue?: string;
  hash?: string;
  sort?: string;
  descending?: boolean;
  cursor?: string;
  limit?: number;
  selected?: string;
  column?: string;
  low?: number;
  high?: number;
  high_inclusive?: boolean;
};
export type Page = {
  items: Data[];
  count: number;
  next?: string;
  previous?: string;
  selected?: Data;
  coverage?: Data;
  revision?: string;
};
export type ViewerState = {
  active?: number;
  tab?: string;
  selection?: string;
  field?: string;
  query?: Query;
  focus?: boolean;
  zoom?: number;
  leakage?: {
    query: Query;
    hash?: string;
    left?: string;
    right?: string;
    scroll?: number;
  };
  columns?: {
    cursor?: string;
    revision?: string;
    search?: string;
    role?: string;
    type?: string;
    order?: string;
    scroll?: number;
  };
  classes?: {
    cursor?: string;
    revision?: string;
    search?: string;
    order?: string;
    scroll?: number;
  };
  layers?: {
    search?: string;
    cursor?: string;
    revision?: string;
    grouped?: boolean;
    open?: string[];
    order?: string;
    scroll?: number;
    nonfinite?: boolean;
  };
  rowStart?: number;
  issueField?: string;
  rowFields?: {
    hidden?: string[];
    closed?: boolean;
    mode?: 'table' | 'reader';
  };
  density?: number;
  overlays?: Layers;
  scroll?: number;
};
export type Layers = {
  truth: boolean;
  predictions: boolean;
  masks: boolean;
  confidence: number;
  hidden: string[];
  types: string[];
};
export type ViewerProps = {
  report: Report;
  tab?: string;
  onTabChange?: (tab: string) => void;
  initialState?: ViewerState;
  onStateChange?: (state: ViewerState) => void;
  onFile?: (path: string, locator?: Data) => void;
  onConfirm?: (spec: Data) => void;
  page?: (query: Query, signal: AbortSignal) => Promise<Page>;
  thumbnail?: (path: string, signal: AbortSignal) => string | Promise<Blob>;
  fullImage?: (path: string, signal: AbortSignal) => string | Promise<Blob>;
  overviewActions?: ReactNode;
  hideExport?: boolean;
  renderExport?: (open: () => void) => ReactNode;
  offline?: boolean;
  onRefresh?: () => void;
};
export type PanelProps = ViewerProps & {
  state: ViewerState;
  update: (s: ViewerState) => void;
};
export const obj = (v: unknown): Data =>
  v && typeof v === 'object' && !Array.isArray(v) ? (v as Data) : {};
export const list = (v: unknown): Data[] =>
  Array.isArray(v)
    ? v.filter((x) => x && typeof x === 'object' && !Array.isArray(x))
    : [];
export const strings = (v: unknown): string[] =>
  Array.isArray(v) ? v.filter((x) => typeof x === 'string') : [];
export const str = (v: unknown): string => (typeof v === 'string' ? v : '');
export const num = (v: unknown): number =>
  typeof v === 'number' && Number.isFinite(v) ? v : 0;
export const unique = (v: string[]) => [...new Set(v.filter(Boolean))];
export const title = (r: Report) =>
  str(r.source.name) || str(r.source.path) || str(r.structure.format) || r.kind;
export const fmt = (v: unknown): string =>
  v === undefined || v === null || v === ''
    ? '—'
    : typeof v === 'number'
      ? v.toLocaleString('en-US', { maximumSignificantDigits: 7 })
      : typeof v === 'string'
        ? v
        : JSON.stringify(v);
export const matches = (a: string, q: string) =>
  a.toLocaleLowerCase().includes(q.trim().toLocaleLowerCase());
export function size(v: unknown) {
  if (typeof v !== 'number' || v < 0) return '—';
  const i = Math.max(0, Math.min(4, Math.floor(Math.log10(v) / 3)));
  return (
    fmt(+(v / 1000 ** i).toPrecision(3)) +
    ' ' +
    ['B', 'KB', 'MB', 'GB', 'TB'][i]
  );
}
export function scope(r: Report, coverage?: Data) {
  const sample = coverage ?? obj(r.coverage.sample),
    c = Object.keys(sample).length ? sample : r.coverage;
  return [
    c.processed != null
      ? fmt(c.processed) + (c.total != null ? ' of ' + fmt(c.total) : '')
      : '',
    str(c.method),
    c.seed != null && c.method !== 'all records' ? 'seed ' + fmt(c.seed) : '',
    c.complete === false ? 'Partial' : '',
  ]
    .filter(Boolean)
    .join(' · ');
}
export function save(blob: Blob, name: string) {
  const a = document.createElement('a');
  const url = URL.createObjectURL(blob);
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
export function csvChunk(rows: Data[], fields: string[], header: boolean) {
  function cell(v: unknown) {
    const s =
      v == null ? '' : typeof v === 'object' ? JSON.stringify(v) : String(v);
    return (
      '"' +
      (typeof v === 'string' && /^[\s]*[=+@-]/.test(s) ? "'" : '') +
      s.replaceAll('"', '""') +
      '"'
    );
  }
  const lines = rows.map((r) => fields.map((k) => cell(r[k])).join(','));
  if (header) lines.unshift(fields.map(cell).join(','));
  return lines.join('\r\n') + '\r\n';
}
export function csv(rows: Data[], name = 'rows') {
  const fields = unique(rows.flatMap((r) => Object.keys(r)));
  save(
    new Blob([csvChunk(rows, fields, true)], {
      type: 'text/csv;charset=utf-8',
    }),
    name + '.csv',
  );
}
export function imageUrl(v: unknown) {
  return typeof v === 'string' &&
    /^data:image\/(?:png|webp|jpeg);base64,[A-Za-z0-9+/=]+$/.test(v)
    ? v
    : undefined;
}
export function Header({
  name,
  items,
  children,
}: {
  name: string;
  items: Data;
  children?: ReactNode;
}) {
  return (
    <>
      <div className="lv-tools">
        <h1>{name}</h1>
        {children}
      </div>
      <div className="lv-meta">
        {Object.entries(items)
          .filter(([, v]) => v != null)
          .map(([label, v]) => (
            <div key={label}>
              <small>{label}</small>
              <div>{fmt(v)}</div>
            </div>
          ))}
      </div>
    </>
  );
}
export function Facts({
  items,
  literal = false,
  emptyFields,
}: {
  items: Data;
  emptyFields?: ReadonlySet<string>;
  literal?: boolean;
}) {
  return (
    <dl>
      {Object.entries(items)
        .filter(([, v]) => v !== undefined)
        .map(([k, v]) => (
          <div
            key={k}
            className={emptyFields?.has(k) ? 'lv-empty-field' : undefined}
          >
            <dt>{literal ? k : k.replaceAll('_', ' ')}</dt>
            <dd>{fmt(v)}</dd>
          </div>
        ))}
    </dl>
  );
}
export function Search({
  placeholder,
  value,
  change,
}: {
  placeholder: string;
  value: string;
  change: (q: string) => void;
}) {
  return (
    <input
      type="search"
      aria-label={placeholder}
      placeholder={placeholder}
      value={value}
      onChange={(e) => change(e.target.value)}
    />
  );
}
export function Choose({
  label,
  items,
  value,
  change,
}: {
  label: string;
  items: string[];
  value?: string;
  change: (v: string) => void;
}) {
  return items.length > 0 || value ? (
    <select
      aria-label={label}
      value={value ?? ''}
      onChange={(e) => change(e.target.value)}
    >
      <option value="">{label}</option>
      {items.map((i) => (
        <option key={i}>{i}</option>
      ))}
    </select>
  ) : null;
}
export function Tabs({
  tabs,
  active,
  change,
}: {
  tabs: string[];
  active: string;
  change: (v: string) => void;
}) {
  return (
    <div className="lv-tabs">
      {tabs.map((t) => (
        <button key={t} aria-pressed={t === active} onClick={() => change(t)}>
          {t}
        </button>
      ))}
    </div>
  );
}
export function Pager({
  description,
  unit,
  prev,
  next,
}: {
  description: string;
  unit?: string;
  prev?: (() => void) | false;
  next?: (() => void) | false;
}) {
  return (
    <div className="lv-tools lv-pager">
      <span>{description}</span>
      <button disabled={!prev} onClick={prev || undefined}>
        ‹ Previous{unit && ' ' + unit}
      </button>
      <button disabled={!next} onClick={next || undefined}>
        Next{unit && ' ' + unit} ›
      </button>
    </div>
  );
}
export function WindowList({
  header,
  minWidth,
  count,
  columns = 1,
  height = 42,
  render,
  scroll,
  onScroll,
}: {
  header?: ReactNode;
  minWidth?: number;
  count: number;
  columns?: number;
  height?: number;
  render: (i: number) => ReactNode;
  scroll?: number;
  onScroll?: (top: number) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [top, setTop] = useState(scroll ?? 0);
  const lines = Math.ceil(count / columns),
    start = Math.max(0, Math.min(lines - 1, Math.floor(top / height) - 2)),
    end = Math.min(lines, start + Math.ceil(640 / height) + 4);
  useLayoutEffect(() => {
    const node = ref.current;
    if (!node || !count) return;
    if (scroll != null && Math.abs(node.scrollTop - scroll) >= 1)
      node.scrollTop = scroll;
    setTop(node.scrollTop);
  }, [scroll, count, columns, height]);
  return (
    <div
      className="lv-window"
      ref={ref}
      onScroll={(e) => {
        if (!count) return;
        setTop(e.currentTarget.scrollTop);
        onScroll?.(e.currentTarget.scrollTop);
      }}
    >
      {header}
      {count ? (
        <div
          style={{
            minWidth,
            height: height * lines,
            paddingTop: start * height,
            display: 'grid',
            gridTemplateColumns: 'repeat(' + columns + ',minmax(0,1fr))',
            gridAutoRows: height,
            alignContent: 'start',
          }}
        >
          {Array.from(
            { length: Math.min(count, end * columns) - start * columns },
            (_, i) => (
              <div style={{ minWidth: 0 }} key={i + start * columns}>
                {render(i + start * columns)}
              </div>
            ),
          )}
        </div>
      ) : (
        <p className="lv-pad">No matching results</p>
      )}
    </div>
  );
}
export type Bin = { low: number; high: number; count: number };
function binsOf(v: unknown): Bin[] {
  if (Array.isArray(v))
    return list(v)
      .filter((b) => [b.low, b.high, b.count].every(Number.isFinite))
      .map((b) => ({
        low: num(b.low),
        high: num(b.high),
        count: num(b.count),
      }));
  const { edges, counts } = obj(v);
  return Array.isArray(edges) &&
    Array.isArray(counts) &&
    edges.length === counts.length + 1
    ? counts.map((n, i) => ({
        low: num(edges[i]),
        high: num(edges[i + 1]),
        count: num(n),
      }))
    : [];
}
export function Histogram({
  data,
  mini = false,
  select,
  name = 'Distribution',
  unit,
}: {
  data: unknown;
  mini?: boolean;
  select?: (b: Bin, last: boolean) => void;
  name?: string;
  unit?: string;
}) {
  const [log, setLog] = useState(false),
    [at, setAt] = useState(0);
  const bins = binsOf(data);
  if (!bins.length) return null;
  const total = bins.reduce((s, b) => s + b.count, 0);
  const f = (v: number) => (log ? Math.log1p(v) : v),
    max = bins.reduce((m, b) => Math.max(m, f(b.count)), 1);
  const ratio = (n: number) => f(n) / max;
  const index = Math.min(at, bins.length - 1),
    active = bins[index];
  const label = (i: number) => {
    const { low, high } = bins[i];
    if (unit && low === high)
      return fmt(low) + ' ' + (low === 1 ? 'character' : unit);
    return (
      '[' +
      fmt(low) +
      ', ' +
      fmt(high) +
      (i === bins.length - 1 ? ']' : ')') +
      (unit ? ' ' + unit : '')
    );
  };
  function png() {
    const c = document.createElement('canvas');
    c.width = 1000;
    c.height = 460;
    const ctx = c.getContext('2d')!;
    ctx.fillStyle = '#212121';
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.fillStyle = 'white';
    ctx.font = '20px system-ui';
    ctx.fillText(name + ' · ' + (log ? 'Log' : 'Linear'), 24, 34);
    ctx.fillText(fmt(bins[0].low), 24, 442);
    ctx.textAlign = 'right';
    ctx.fillText(fmt(bins.at(-1)?.high), 976, 442);
    bins.forEach((b, i) => {
      const w = 952 / bins.length,
        h = 338 * ratio(b.count);
      ctx.fillStyle = i === index ? '#ffd34d' : '#60a5fa';
      ctx.fillRect(24 + i * w, 404 - h, Math.max(1, w - 2), h);
    });
    c.toBlob((blob) => blob && save(blob, 'distribution.png'));
  }
  if (bins.length === 1 && active.low === active.high) {
    if (mini)
      return <span>{unit === 'characters' ? 'Fixed length' : 'Constant'}</span>;
    return (
      <div className="lv-chart">
        <b>{name}</b>
        <p>
          {fmt(total)} {total === 1 ? 'record' : 'records'} · {label(0)}
        </p>
        {select && (
          <button className="lv-link" onClick={() => select(active, true)}>
            Show matching rows →
          </button>
        )}
      </div>
    );
  }
  if (mini)
    return (
      <span className="lv-mini">
        {bins.slice(0, 40).map((b, i) => (
          <i key={i} style={{ height: 100 * ratio(b.count) + '%' }} />
        ))}
      </span>
    );
  return (
    <div className="lv-chart">
      <div className="lv-tools">
        <b>{name}</b>
        <button aria-pressed={!log} onClick={() => setLog(false)}>
          Linear
        </button>
        <button aria-pressed={log} onClick={() => setLog(true)}>
          Log
        </button>
        <button title="Download chart PNG" onClick={png}>
          ↓
        </button>
      </div>
      <div className="lv-bars">
        {bins.map((b, i) => (
          <button
            key={i}
            title={label(i) + ' · ' + fmt(b.count)}
            aria-pressed={i === index}
            onMouseEnter={() => setAt(i)}
            onFocus={() => setAt(i)}
            onClick={() => {
              setAt(i);
              select?.(b, i === bins.length - 1);
            }}
          >
            <i style={{ height: 100 * ratio(b.count) + '%' }} />
          </button>
        ))}
      </div>
      <div className="lv-tools">
        <small>{fmt(bins[0].low)}</small>
        <small>{fmt(bins.at(-1)?.high)}</small>
      </div>
      <div className="lv-tools">
        <b>{label(index)}</b>
        <span>
          {fmt(active.count)}{' '}
          {total ? ' · ' + ((100 * active.count) / total).toFixed(1) + '%' : ''}
        </span>
      </div>
      {select && (
        <button
          className="lv-link"
          onClick={() => select(active, index === bins.length - 1)}
        >
          Show matching rows →
        </button>
      )}
    </div>
  );
}
export function Measures({ data: d }: { data: Data }) {
  const suffix = d.units === 'characters' ? ' (chars)' : '';
  const join = (...args: unknown[]) =>
    args.some((a) => a != null) ? args.map(fmt).join(' · ') : undefined;
  return (
    <Facts
      items={{
        Count: d.count ?? d.finite,
        ['Mean · Std' + suffix]: join(d.mean, d.std),
        ['Min · Max' + suffix]: join(d.min, d.max),
        ['p1 · p50 · p99' + suffix]: join(d.p1, d.p50, d.p99),
        Zeros: suffix ? undefined : d.zeros,
        'Empty · NaN · Inf': suffix ? undefined : join(d.missing, d.nan, d.inf),
        Empty: suffix && !num(d.missing) ? d.missing : undefined,
        Distinct: d.distinct,
      }}
    />
  );
}
