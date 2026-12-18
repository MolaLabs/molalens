import {
  Choose,
  Facts,
  Histogram,
  Measures,
  Pager,
  Search,
  WindowList,
  csv,
  fmt,
  list,
  matches,
  num,
  obj,
  scope,
  str,
  strings,
  unique,
  type Data,
  type PanelProps,
  type Query,
} from './core';
import { StreamMatches } from './stream';
import { Images, SampleInspector } from './images';

import { PAGE_SIZE, usePage } from './page';

function useCatalog(
  props: PanelProps,
  collection: 'columns' | 'classes',
  count: number,
) {
  const { report, state, update, page } = props;
  const local = list(report.stats[collection]);
  const view = state[collection] ?? {};
  const indexed = !!page && count > local.length && local.length >= 256;
  const { window, busy, error, recovered } = usePage(
    { report, page: indexed ? page : undefined },
    {
      collection,
      cursor: view.cursor,
      revision: view.revision,
      q: view.search,
      sort: 'name',
      descending: view.order === 'Name Z–A',
    },
  );
  const go = (cursor?: string) =>
    update({
      [collection]: { ...view, cursor, revision: window?.revision, scroll: 0 },
    });
  const pager =
    indexed &&
    (busy || error ? (
      <p>{error || 'Loading…'}</p>
    ) : (
      window && (
        <>
          {recovered && <p role="status">{recovered}</p>}
          <Pager
            description={
              fmt(window.items.length) +
              ' in this window · ' +
              fmt(window.count) +
              ' indexed ' +
              collection
            }
            prev={!!window.previous && (() => go(window.previous))}
            next={!!window.next && (() => go(window.next))}
          />
        </>
      )
    ));
  return { source: indexed ? (window?.items ?? []) : local, pager, indexed };
}

export function Columns(props: PanelProps) {
  const { report: r, state, update } = props;
  const fields = list(r.structure.fields);
  const catalog = useCatalog(props, 'columns', fields.length);
  const {
    search: q = '',
    role = '',
    type = '',
    order = '',
    scroll = 0,
  } = state.columns ?? {};
  function change(patch: Partial<NonNullable<PanelProps['state']['columns']>>) {
    update({ columns: { ...state.columns, scroll: 0, ...patch } });
  }
  const source =
    catalog.indexed || catalog.source.length ? catalog.source : fields;
  const rows = source.filter(
    (c) =>
      (catalog.indexed || matches(str(c.name), q)) &&
      (catalog.indexed || !role || c.role === role) &&
      (catalog.indexed || !type || c.type === type),
  );
  if (order && !catalog.indexed)
    rows.sort((a, b) =>
      order === 'Most missing'
        ? num(b.missing) - num(a.missing)
        : str(a.name).localeCompare(str(b.name)),
    );
  const c = rows.find((c) => c.name === state.field) ?? rows[0];
  const sample = obj(r.coverage.sample),
    den = num(sample.processed);
  return (
    <>
      <div className="lv-tools">
        <b>
          {rows.length} columns <small>{scope(r)}</small>
        </b>
        <Search
          value={q}
          change={(search) => change({ search, cursor: undefined })}
          placeholder="Find a column"
        />
        {!catalog.indexed && (
          <>
            <Choose
              value={role}
              change={(role) => change({ role })}
              items={unique(source.map((c) => str(c.role)))}
              label="All roles"
            />
            <Choose
              value={type}
              change={(type) => change({ type })}
              items={unique(source.map((c) => str(c.type)))}
              label="All types"
            />
          </>
        )}
        <Choose
          value={order}
          change={(order) => change({ order, cursor: undefined })}
          items={catalog.indexed ? ['Name Z–A'] : ['Name', 'Most missing']}
          label={catalog.indexed ? 'Name A–Z' : 'Schema order'}
        />
        <button disabled={!rows.length} onClick={() => csv(rows, 'columns')}>
          {catalog.indexed ? 'Current page CSV ↓' : 'CSV ↓'}
        </button>
      </div>
      {catalog.pager}
      <div className="lv-pair">
        <div className="lv-card lv-list">
          <div className="lv-row lv-column">
            <b>Column</b>
            <b>Role</b>
            <b>Distribution</b>
            <b>Mean</b>
            <b>Empty</b>
          </div>
          <WindowList
            scroll={scroll}
            onScroll={(scroll) => change({ scroll })}
            height={44}
            count={rows.length}
            render={(i) => {
              const row = rows[i];
              return (
                <button
                  className="lv-row lv-column"
                  aria-pressed={row === c}
                  onClick={() => update({ field: str(row.name) })}
                >
                  <span title={str(row.name)}>
                    <code>{fmt(row.name)}</code> <small>{fmt(row.type)}</small>
                  </span>
                  <span>{fmt(row.role)}</span>
                  <span>
                    {list(row.histogram).length ? (
                      <Histogram
                        data={row.histogram}
                        mini
                        unit={
                          row.units === 'characters' && row.distinct !== 1
                            ? 'characters'
                            : undefined
                        }
                      />
                    ) : row.distinct != null ? (
                      fmt(row.distinct) + ' values'
                    ) : (
                      '—'
                    )}
                  </span>
                  <span title={fmt(row.mean)}>
                    {typeof row.mean === 'number'
                      ? row.mean.toLocaleString('en-US', {
                          maximumFractionDigits: 2,
                        })
                      : fmt(row.mean)}
                    {row.mean != null && row.units === 'characters' && ' chars'}
                  </span>
                  <span>
                    {den && row.missing != null
                      ? fmt(+((100 * num(row.missing)) / den).toFixed(2)) + '%'
                      : fmt(row.missing)}
                  </span>
                </button>
              );
            }}
          />
        </div>
        {c && (
          <div className="lv-card">
            <h2>
              <code>{fmt(c.name)}</code>
            </h2>
            <p>
              {fmt(c.type)} · {fmt(c.role)} · {scope(r)}
            </p>
            <Histogram
              key={str(c.name)}
              data={c.histogram}
              name={
                c.units === 'characters'
                  ? c.distinct == null
                    ? 'Rows by text length'
                    : 'Text length · ' +
                      fmt(c.distinct) +
                      (c.distinct === 1
                        ? ' distinct value'
                        : ' distinct values')
                  : 'Rows by value'
              }
              unit={c.units === 'characters' ? 'characters' : undefined}
              select={(b, last) =>
                update({
                  tab: 'Rows',
                  query: {
                    column: str(c.name),
                    low: b.low,
                    high: b.high,
                    high_inclusive: last,
                  },
                  selection: undefined,
                  scroll: 0,
                })
              }
            />
            <Measures data={c} />
          </div>
        )}
      </div>
    </>
  );
}
export function Classes(props: PanelProps) {
  const { report: r, state, update } = props;
  const catalog = useCatalog(
    props,
    'classes',
    num(obj(r.spec.measured).class_count),
  );
  const { search: q = '', order = '', scroll = 0 } = state.classes ?? {};
  const source = catalog.source;
  const rows = source.filter((c) => catalog.indexed || matches(str(c.name), q));
  const splits = unique(source.flatMap((r) => Object.keys(obj(r.splits))));
  if (order && !catalog.indexed)
    rows.sort((a, b) => {
      const key =
        order === 'Most images'
          ? 'images'
          : order === 'Most instances'
            ? 'instances'
            : '';
      return (
        (key ? num(b[key]) - num(a[key]) : 0) ||
        str(a.name).localeCompare(str(b.name))
      );
    });
  const current = rows.find((r) => r.name === state.field) || rows[0];
  const template = {
    gridTemplateColumns:
      'minmax(120px,2fr) repeat(' + (splits.length + 2) + ',minmax(80px,1fr))',
  };
  const open = (row: Data, split?: string) =>
    update({
      tab: 'Samples',
      field: str(row.name),
      query: { label: str(row.name), split },
      selection: undefined,
      scroll: 0,
    });
  return (
    <>
      <div className="lv-tools">
        <b>{rows.length} classes</b>
        <small>Unique images per class</small>
        <Search
          placeholder="Find a class"
          value={q}
          change={(search) => update({ classes: { search, order } })}
        />
        <Choose
          label={catalog.indexed ? 'Name A–Z' : 'Report order'}
          items={
            catalog.indexed
              ? ['Name Z–A']
              : ['Name', 'Most images', 'Most instances']
          }
          value={order}
          change={(order) => update({ classes: { search: q, order } })}
        />
        <button disabled={!rows.length} onClick={() => csv(rows, 'classes')}>
          {catalog.indexed ? 'Current page CSV ↓' : 'CSV ↓'}
        </button>
      </div>
      {catalog.pager}
      <div className="lv-pair">
        <div className="lv-card lv-list">
          <div className="lv-row" style={template}>
            {['Class', 'Images', 'Instances', ...splits].map((t) => (
              <b key={t}>{t}</b>
            ))}
          </div>
          <WindowList
            count={rows.length}
            scroll={scroll}
            onScroll={(scroll) =>
              update({ classes: { ...state.classes, scroll } })
            }
            render={(i) => {
              const row = rows[i],
                counts = obj(row.splits);
              return (
                <div
                  className="lv-row"
                  data-picked={row === current}
                  style={template}
                >
                  <button onClick={() => update({ field: str(row.name) })}>
                    {fmt(row.name)}
                  </button>
                  <button onClick={() => open(row)}>{fmt(row.images)}</button>
                  <span>{fmt(row.instances)}</span>
                  {splits.map((s) => (
                    <button
                      key={s}
                      onClick={() => open(row, s)}
                      disabled={!counts[s]}
                    >
                      {fmt(counts[s])}
                    </button>
                  ))}
                </div>
              );
            }}
          />
        </div>
        {current && (
          <div className="lv-card">
            <h2>{fmt(current.name)}</h2>
            <Facts
              items={{
                Images: current.images,
                Instances: current.instances,
                ...obj(current.splits),
              }}
            />
            <div className="lv-film">
              {r.previews
                .filter((row) =>
                  strings(row.labels).includes(str(current.name)),
                )
                .slice(0, 4)
                .map((row) => (
                  <button
                    key={str(row.id)}
                    onClick={() =>
                      update({
                        tab: 'Samples',
                        focus: true,
                        selection: str(row.id),
                        query: { label: str(current.name) },
                      })
                    }
                  >
                    {str(row.path)}
                  </button>
                ))}
            </div>
            <button className="lv-primary" onClick={() => open(current)}>
              Show images →
            </button>
          </div>
        )}
      </div>
    </>
  );
}

function embedded(rows: Data[], query: Query) {
  const {
    q,
    split,
    label,
    issue,
    column,
    path_filter,
    low,
    high,
    high_inclusive,
    sort,
    descending,
  } = query;
  const seen = new Map<string, string>();
  const leaking = new Set<string>();
  if (issue === 'split leakage')
    for (const row of rows) {
      const hash = str(row.hash),
        split = str(row.split);
      if (!hash || !split) continue;
      if (seen.has(hash) && seen.get(hash) !== split) leaking.add(hash);
      else seen.set(hash, split);
    }
  const items = rows.filter((r) => {
    if (
      q &&
      !matches(fmt([r.path, r.id, r.values, r.text, r.turns, r.labels]), q)
    )
      return false;
    if (
      (split && r.split !== split) ||
      (label && !strings(r.labels).includes(label)) ||
      (issue &&
        !strings(r.issues).includes(issue) &&
        !leaking.has(str(r.hash))) ||
      (path_filter && r.path !== path_filter)
    )
      return false;
    if (column) {
      const raw = column === '__length__' ? r.length : obj(r.values)[column];
      const n = typeof raw === 'string' ? [...raw].length : raw;
      if (
        typeof n !== 'number' ||
        (low != null && n < low) ||
        (high != null && (high_inclusive ? n > high : n >= high))
      )
        return false;
    }
    return true;
  });
  const field = sort || 'id';
  items.sort((a, b) => {
    const d =
      field === 'length'
        ? num(a.length) - num(b.length)
        : str(a[field]).localeCompare(str(b[field]));
    return (descending ? -1 : 1) * (d || str(a.id).localeCompare(str(b.id)));
  });
  return { items, count: items.length };
}

function Conversations({
  rows,
  row,
  select,
  props,
}: {
  rows: Data[];
  row?: Data;
  select: (r: Data) => void;
  props: PanelProps;
}) {
  const length = obj(props.report.stats.length);
  return (
    <div className="lv-pair">
      <div>
        {!!length.histogram && (
          <div className="lv-card">
            <Histogram
              data={length.histogram}
              name={fmt(length.unit) + ' · ' + scope(props.report)}
              select={(b, last) =>
                props.update({
                  query: {
                    column: '__length__',
                    low: b.low,
                    high: b.high,
                    high_inclusive: last,
                  },
                  selection: undefined,
                })
              }
            />
            <small>
              p50 {fmt(length.p50)} · p99 {fmt(length.p99)}
            </small>
          </div>
        )}
        <div className="lv-card lv-list">
          <div className="lv-row lv-text">
            <b>ID</b>
            <b>Text</b>
            <b>Turns</b>
            <b>Length</b>
          </div>
          <WindowList
            count={rows.length}
            scroll={props.state.scroll ?? 0}
            onScroll={(scroll) => props.update({ scroll })}
            render={(i) => {
              const item = rows[i],
                turns = list(item.turns);
              return (
                <button
                  className="lv-row lv-text"
                  aria-pressed={row === item}
                  onClick={() => select(item)}
                >
                  <code>{str(item.id).slice(0, 9)}</code>
                  <span>{fmt(item.text ?? turns[0]?.content)}</span>
                  <span>{turns.length || '—'}</span>
                  <span>{fmt(item.length)}</span>
                </button>
              );
            }}
          />
        </div>
      </div>
      {row && (
        <div>
          <div className="lv-card">
            <h2>
              {fmt(row.length)} {fmt(length.unit)}
            </h2>
            {list(row.turns).length ? (
              list(row.turns).map((t, i) => (
                <div className="lv-turn" data-role={str(t.role)} key={i}>
                  <small>{fmt(t.role)}</small>
                  <div>{str(t.content) || 'Empty turn'}</div>
                </div>
              ))
            ) : (
              <div className="lv-plain">{fmt(row.text)}</div>
            )}
          </div>
          <SampleInspector row={row} onFile={props.onFile} />
        </div>
      )}
    </div>
  );
}
function Table({
  rows,
  row,
  select,
  props,
}: {
  rows: Data[];
  row?: Data;
  select: (r: Data) => void;
  props: PanelProps;
}) {
  const { search: q = '', start = 0 } = props.state.rowFields ?? {};
  const setStart = (start: number) =>
    props.update({ rowFields: { start, search: q } });
  const setQ = (search: string) =>
    props.update({ rowFields: { start, search } });
  const fields = unique([
    ...list(props.report.structure.fields).map((c) => str(c.name)),
    ...rows.flatMap((r) => Object.keys(obj(r.values))),
  ]);
  const missing = props.state.query?.issue === 'empty value';
  const empty = (value: unknown) => missing && (value == null || value === '');
  const display = (value: unknown) => (empty(value) ? 'Missing' : fmt(value));
  const values = obj(row?.values);
  const emptyFields = new Set(strings(obj(row?.stats).missing));
  if (missing || strings(row?.issues).includes('empty value')) {
    for (const [key, value] of Object.entries(values))
      if (value == null || value === '') emptyFields.add(key);
  }
  const id = fields.find((k) => /^(?:.*_)?id$/i.test(k) && values[k] != null);
  const ordered = missing
    ? [...fields].sort((a, b) => {
        const rank = (key: string) =>
          key === id ? 0 : empty(values[key]) ? 1 : 2;
        return rank(a) - rank(b);
      })
    : fields;
  const view = ordered.slice(start, start + 6);
  const style = {
    gridTemplateColumns:
      'repeat(' + Math.max(view.length, 1) + ',minmax(64px,1fr))',
  };
  return (
    <div className="lv-pair">
      <div>
        <div className="lv-card lv-list">
          {fields.length > 6 && (
            <Pager
              unit="columns"
              description={
                fmt(start + 1) +
                '–' +
                fmt(start + view.length) +
                ' of ' +
                fields.length +
                ' columns'
              }
              prev={start > 0 && (() => setStart(start - 6))}
              next={start + 6 < fields.length && (() => setStart(start + 6))}
            />
          )}
          <div className="lv-row lv-field-header" style={style}>
            {view.map((k) => (
              <b key={k} title={k}>
                {k.split(/(?<=[_.-])/).map((part, i) => (
                  <span key={i}>
                    {part}
                    <wbr />
                  </span>
                ))}
              </b>
            ))}
          </div>
          <WindowList
            count={rows.length}
            height={38}
            scroll={props.state.scroll}
            onScroll={(scroll) => props.update({ scroll })}
            render={(i) => (
              <button
                className="lv-row"
                style={style}
                aria-pressed={row === rows[i]}
                onClick={() => select(rows[i])}
              >
                {view.map((k) => (
                  <span
                    key={k}
                    className={
                      empty(obj(rows[i].values)[k]) ? 'lv-missing' : undefined
                    }
                  >
                    {display(obj(rows[i].values)[k])}
                  </span>
                ))}
              </button>
            )}
          />
        </div>
      </div>
      {row && (
        <div>
          <div className="lv-card">
            <div className="lv-tools">
              <div>
                {id && (
                  <code>
                    {id} · {fmt(values[id])}
                  </code>
                )}
                <small style={{ display: 'block' }} title={str(row.id)}>
                  Sample ID · {str(row.id).slice(0, 12)}
                </small>
              </div>
              <button
                onClick={() =>
                  navigator.clipboard.writeText(JSON.stringify(row.values))
                }
              >
                Copy JSON
              </button>
            </div>
            {emptyFields.size > 0 && (
              <div className="lv-empty-field">
                {emptyFields.size === 1 ? 'Empty value' : 'Empty values'} ·{' '}
                <code>{[...emptyFields].join(', ')}</code>
              </div>
            )}
            <Search value={q} change={setQ} placeholder="Find a field" />
            <Facts
              literal
              emptyFields={emptyFields}
              items={Object.fromEntries(
                Object.entries(values)
                  .filter(([k]) => matches(k, q))
                  .map(([k, v]) => [
                    k,
                    emptyFields.has(k) ? 'Empty' : display(v),
                  ]),
              )}
            />
          </div>
          <SampleInspector row={row} onFile={props.onFile} />
        </div>
      )}
    </div>
  );
}

export function DatasetView(props: PanelProps) {
  const { report: r, state, update, page } = props;
  const leak = state.leakage;
  const query = leak
    ? { ...leak.query, issue: 'split leakage' }
    : (state.query ?? {});
  const { window, busy, error, recovered, request } = usePage(
    props,
    query,
    leak ? undefined : state.selection,
  );
  const { items: rows, count } = page
    ? (window ?? { items: [], count: 0 })
    : embedded(r.previews, query);
  const pinned =
    window?.selected?.id === state.selection &&
    !rows.some((r) => r.id === state.selection)
      ? window?.selected
      : undefined;
  const row = rows.find((i) => i.id === state.selection) ?? pinned ?? rows[0];
  const select = (item: Data) => update({ selection: str(item.id) });
  const start = !window?.previous || recovered ? 0 : state.rowStart;
  const filter = (patch: Query, rowStart?: number) => {
    const next = { ...query, cursor: undefined, ...patch };
    if (leak) update({ leakage: { query: next }, rowStart });
    else
      update({
        query: next,
        scroll: 0,
        selection: undefined,
        rowStart,
        rowFields: undefined,
      });
  };
  const images = r.modalities.includes('image'),
    text = r.modalities.includes('text');
  const all = [...r.previews, ...rows];
  const labels = unique([
    query.label ?? '',
    ...list(r.stats.classes).map((c) => str(c.name)),
    ...all.flatMap((i) => strings(i.labels)),
  ]);
  const splits = unique([
    ...strings(r.spec.splits),
    ...all.map((i) => str(i.split)),
  ]);
  const issues = unique([
    query.issue ?? '',
    ...r.checks.filter((c) => num(c.count) > 0).map((c) => str(c.name)),
    ...all.flatMap((i) => strings(i.issues)),
  ]);
  const sort = ['path', 'split', 'length'],
    names = ['File name', 'Split', 'Length'];
  return (
    <>
      <div className="lv-tools">
        <Search
          placeholder={
            images
              ? 'Find by file name or ID'
              : text
                ? 'Search any turn'
                : 'Find a row'
          }
          value={query.q ?? ''}
          change={(v) => filter({ q: v })}
        />
        <Choose
          value={query.split}
          items={splits}
          label="All splits"
          change={(v) => filter({ split: v || undefined })}
        />
        <Choose
          value={query.label}
          items={labels}
          label="All classes"
          change={(v) => filter({ label: v || undefined })}
        />
        {!leak && !!issues.length && (
          <select
            aria-label="Issues"
            value={query.issue ?? ''}
            onChange={(e) => filter({ issue: e.target.value || undefined })}
          >
            <option value="">All checks</option>
            {issues.map((i) => (
              <option key={i}>{i}</option>
            ))}
          </select>
        )}
        <Choose
          label="Sample ID"
          value={names[sort.indexOf(query.sort ?? '')]}
          items={names.slice(0, text ? 3 : 2)}
          change={(v) => filter({ sort: sort[names.indexOf(v)] || 'id' })}
        />
        <button
          title="Reverse sort"
          onClick={() =>
            filter({ sort: query.sort || 'id', descending: !query.descending })
          }
        >
          {query.descending ? '↓' : '↑'}
        </button>
        {!leak && (
          <details className="lv-export">
            <summary>Export CSV ▾</summary>
            <div>
              <button
                disabled={!rows.length}
                onClick={() =>
                  csv(
                    rows.map(({ path, id, split, values, text, turns }) => ({
                      path,
                      id,
                      split,
                      ...obj(values),
                      text,
                      turns,
                    })),
                    'matches',
                  )
                }
              >
                {page ? 'Current page' : 'Matching rows'}
              </button>
              {page && window?.revision && count > 0 && (
                <StreamMatches
                  key={request}
                  page={page}
                  query={query}
                  revision={window.revision}
                  count={count}
                />
              )}
            </div>
          </details>
        )}
        {leak && rows.length > 0 && (
          <button
            onClick={() =>
              csv(
                rows.map(({ path, locator, split, hash }) => ({
                  path,
                  locator,
                  split,
                  hash,
                })),
                'leakage',
              )
            }
          >
            {rows.length === count
              ? 'Export affected paths ↓'
              : 'Window paths ↓'}
          </button>
        )}
        {page &&
          window?.revision &&
          count > 0 &&
          leak &&
          count > rows.length && (
            <StreamMatches
              key={request}
              page={page}
              query={query}
              revision={window.revision}
              pathsOnly={!!leak}
              count={count}
            />
          )}
      </div>
      <div className="lv-tools">
        <span>
          {busy
            ? 'Loading…'
            : error ||
              fmt(count) +
                (count === 1 ? ' match · ' : ' matches · ') +
                (page
                  ? 'indexed records · ' +
                    scope(r, query.column ? undefined : window?.coverage)
                  : 'embedded sample · ' +
                    fmt(r.previews.length) +
                    ' available')}
        </span>
        {recovered && <small role="status">{recovered}</small>}
        {pinned && (
          <button onClick={() => filter({ q: str(pinned.id) })}>
            Show selected record outside this window
          </button>
        )}
        {query.column && (
          <button
            onClick={() =>
              filter({
                column: undefined,
                low: undefined,
                high: undefined,
                high_inclusive: undefined,
              })
            }
          >
            {query.column} [{fmt(query.low)}, {fmt(query.high)}
            {query.high_inclusive ? ']' : ')'} ×
          </button>
        )}
        {query.path_filter && (
          <button onClick={() => filter({ path_filter: undefined })}>
            {query.path_filter} ×
          </button>
        )}
        {props.onRefresh && <button onClick={props.onRefresh}>Refresh</button>}
      </div>
      {images ? (
        <Images
          {...props}
          rows={rows}
          row={row}
          revision={window?.revision}
          loading={busy}
        />
      ) : text ? (
        <Conversations rows={rows} row={row} select={select} props={props} />
      ) : (
        <Table rows={rows} row={row} select={select} props={props} />
      )}
      {window && (
        <Pager
          unit={images || text ? 'samples' : 'rows'}
          description={
            !count
              ? 'No matches'
              : start == null
                ? `${rows.length} shown · ${fmt(count)} matches`
                : `${images || text ? 'Samples' : 'Rows'} ${fmt(start + 1)}–${fmt(start + rows.length)} of ${fmt(count)} ${count === 1 ? 'match' : 'matches'}`
          }
          prev={
            !!window.previous &&
            (() =>
              filter(
                { cursor: window.previous, revision: window.revision },
                start == null ? undefined : Math.max(0, start - PAGE_SIZE),
              ))
          }
          next={
            !!window.next &&
            (() =>
              filter(
                { cursor: window.next, revision: window.revision },
                start == null ? undefined : start + rows.length,
              ))
          }
        />
      )}
    </>
  );
}
