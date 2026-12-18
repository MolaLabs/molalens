import { useState } from 'react';
import { usePage } from './page';
import {
  Choose,
  Pager,
  scope,
  Facts,
  Header,
  Histogram,
  Measures,
  Search,
  WindowList,
  csv,
  fmt,
  list,
  matches,
  num,
  obj,
  str,
  strings,
  type Data,
  type PanelProps,
} from './core';

export function Checks({
  checks,
  command,
  inspect,
  shownCoverage,
  action,
}: {
  shownCoverage?: Data;
  action?: (check: Data) => { label: string; run: () => void } | undefined;
  inspect?: (name: string) => (() => void) | undefined;
  checks: Data[];
  command?: string;
}) {
  const priority = (c: Data) =>
    c.status === 'fail' ? 0 : c.status === 'pass' ? 2 : 1;
  const common = checks.map((c) => obj(c.coverage));
  const first = common[0];
  const shared =
    first &&
    first.processed != null &&
    common.every((c) =>
      ['processed', 'total', 'method', 'unit', 'seed'].every(
        (k) => c[k] === first[k],
      ),
    );
  const repeated = shownCoverage && shared && ['processed','total','method','unit','seed','complete'].every(k=>first[k]===shownCoverage[k])
  const labels: Record<string, string> = {
    pass: 'Passed',
    fail: 'Failed',
    warning: 'Warning',
    unknown: 'Partial',
  };
  return (
    <>
      <div className="lv-card">
        <h2>Checks</h2>
        {shared && !repeated && (
          <small>
            {fmt(first.processed)}
            {first.total != null && first.processed !== first.total
              ? ' of ' + fmt(first.total)
              : ''}{' '}
            {str(first.unit)} · {str(first.method)}
            {first.method !== 'all records' && first.seed != null
              ? ' · seed ' + fmt(first.seed)
              : ''}
          </small>
        )}
        {!checks.length && <p>No checks recorded</p>}
        {[...checks]
          .sort((a, b) => priority(a) - priority(b))
          .map((c, i) => {
            const link = action?.(c);
            const inspectRow = num(c.count) > 0 && inspect?.(str(c.name));
            const coverage = obj(c.coverage);
            const columns = strings(c.affected);
            const count = num(c.count);
            const total = num(coverage.processed);
            const byRow =
              c.name === 'empty value' &&
              count > 0 &&
              total >= count &&
              (coverage.unit === 'rows'||coverage.unit==='records');
            return (
              <div key={i} className="lv-result">
                <span data-status={str(c.status)}>
                  {c.unavailable === true
                    ? 'Unavailable'
                    : (labels[str(c.status)] ?? fmt(c.status))}
                </span>
                <div>
                  <b>{fmt(c.name).replace(/^./, (s) => s.toUpperCase())}</b>
                  {columns.length > 0 && (
                    <code title={columns.join(', ')}>
                      {' '}
                      · {columns.slice(0, 3).join(', ')}
                      {columns.length > 3 && ' +' + (columns.length - 3)}
                    </code>
                  )}
                  {byRow ? (
                    <p>
                      {fmt(count)} of {fmt(total)} {total === 1 ? 'row' : 'rows'} ·{' '}
                      {fmt(Math.round((count * 1000) / total) / 10)}%
                    </p>
                  ) : (
                    c.message !== 'Not fully checked' && <p>{str(c.message)}</p>
                  )}
                  {shared &&
                    coverage.complete === false &&
                    c.status !== 'unknown' && <small>Partial coverage</small>}
                  {!shared && coverage.processed != null && (
                    <small>
                      {fmt(coverage.processed)}
                      {coverage.total != null &&
                        ' of ' + fmt(coverage.total)}{' '}
                      {str(coverage.unit)} · {str(coverage.method)}
                      {coverage.method !== 'all records' &&
                        coverage.seed != null &&
                        ' · seed ' + fmt(coverage.seed)}
                      {coverage.complete === false && ' · Partial'}
                    </small>
                  )}
                </div>
                {(link || inspectRow) && (
                  <button
                    className="lv-link"
                    onClick={link?.run || inspectRow || undefined}
                  >
                    {link?.label ?? 'Show examples →'}
                  </button>
                )}
              </div>
            );
          })}
      </div>
      {command && (
        <div className="lv-card">
          <div className="lv-tools">
            <b>Run this in CI</b>
            <button onClick={() => navigator.clipboard.writeText(command)}>
              Copy
            </button>
          </div>
          <code>{command}</code>
        </div>
      )}
    </>
  );
}

export function Comparison({ result }: { result: Data }) {
  const check = result.kind === 'check';
  return (
    <>
      <Header
        name={
          fmt(result.before ?? result.model) +
          '  ' +
          (check ? '+' : '→') +
          '  ' +
          fmt(result.after ?? result.dataset)
        }
        items={check ? { Result: result.status } : obj(result.stats)}
      />
      {check ? (
        <Checks checks={list(result.checks)} command={str(result.command)} />
      ) : (
        <Diff layers={list(result.layers)} />
      )}
    </>
  );
}
export function Diff({ layers }: { layers: Data[] }) {
  const [q, setQ] = useState('');
  const rows = layers.filter((x) => matches(str(x.name), q));
  return (
    <>
      <div className="lv-tools">
        <b>Relative L2 distance</b>
        <Search placeholder="Find a layer" value={q} change={setQ} />
        <button onClick={() => csv(rows, 'diff')}>CSV ↓</button>
      </div>
      <div className="lv-card lv-list">
        <div className="lv-row lv-diff">
          <b>Layer</b>
          <b>Shape · dtype</b>
          <b>Change</b>
          <b>Note</b>
        </div>
        <WindowList
          count={rows.length}
          height={56}
          render={(i) => {
            const row = rows[i],
              a = obj(row.before),
              b = obj(row.after);
            const shape = (d: Data) => [fmt(d.shape), str(d.dtype)].join(' ');
            return (
              <div className="lv-row lv-diff">
                <code>{fmt(row.name)}</code>
                <span>
                  {shape(a)}
                  {shape(a) !== shape(b) && (
                    <>
                      <br />→ {shape(b)}
                    </>
                  )}
                </span>
                <span>
                  {typeof row.relative_l2 === 'number' && (
                    <progress value={Math.min(1, row.relative_l2)} max={1} />
                  )}{' '}
                  {fmt(row.relative_l2)}
                </span>
                <span>{fmt(row.status)}</span>
              </div>
            );
          }}
        />
      </div>
    </>
  );
}
export function Graph({ report }: { report: PanelProps['report'] }) {
  const nodes = list(report.structure.nodes),
    edges = list(report.structure.edges);
  const [q, setQ] = useState(''),
    [id, pick] = useState(0);
  const rows = nodes.filter((n) => matches(fmt(n), q));
  const node = nodes.find((n) => n.id === id) ?? nodes[0];
  if (!node) return <p>No recorded graph</p>;
  return (
    <>
      <div className="lv-tools">
        <b>
          {nodes.length} nodes · {edges.length} edges
        </b>
        <Search value={q} change={setQ} placeholder="Find an operator" />
      </div>
      <div className="lv-pair">
        <div className="lv-card lv-list">
          <WindowList
            count={rows.length}
            render={(i) => (
              <button
                className="lv-row lv-node"
                aria-pressed={rows[i].id === id}
                onClick={() => pick(num(rows[i].id))}
              >
                <code>{fmt(rows[i].id)}</code>
                <b>{fmt(rows[i].op)}</b>
                <span>{fmt(rows[i].name)}</span>
              </button>
            )}
          />
        </div>
        <div className="lv-card">
          <b>{fmt(node.op)}</b>
          <Facts items={node} />
          {edges
            .filter((e) => e.from === node.id || e.to === node.id)
            .map((e, i) => (
              <button
                className="lv-link"
                key={i}
                onClick={() => pick(num(e.from === id ? e.to : e.from))}
              >
                {fmt(e.from)} → {fmt(e.to)} · {fmt(e.name)}
              </button>
            ))}
        </div>
      </div>
    </>
  );
}
export function nonfinite(layer: Data) {
  const stats = obj(layer.stats);
  return num(stats.nan) + num(stats.inf) > 0;
}

export function ModelView(props: PanelProps) {
  const { report: r, state, update, onFile, page } = props;
  const view = state.layers ?? {};
  const {
    search: q = '',
    grouped: group = true,
    open = [],
    order = '',
    cursor,
  } = view;
  function change(patch: Partial<typeof view>) {
    update({ layers: { ...view, scroll: 0, ...patch } });
  }
  const embedded = list(r.structure.layers);
  const indexed =
    !!page && !view.nonfinite && num(r.stats.tensors) > embedded.length;
  const { window, busy, error, recovered } = usePage(
    { report: r, page: indexed ? page : undefined },
    {
      collection: 'layers',
      q,
      cursor,
      revision: view.revision,
      path_filter: state.query?.path_filter,
      sort: order === 'Most parameters' ? 'params' : 'name',
      descending: !!order,
    },
  );
  const layers = indexed ? (window?.items ?? []) : embedded;
  const filtered = layers.filter(
    (l) =>
      indexed ||
      ((!view.nonfinite || nonfinite(l)) &&
        (!state.query?.path_filter || l.path === state.query.path_filter) &&
        matches(str(l.name) + ' ' + str(l.path), q)),
  );
  if (order && !indexed)
    filtered.sort(
      (a, b) =>
        (order === 'Most parameters' ? num(b.params) - num(a.params) : 0) ||
        str(b.name).localeCompare(str(a.name)),
    );
  const current = filtered.find((l) => l.name === state.field) ?? filtered[0],
    stats = obj(current?.stats);
  const path =
    str(current?.path) ||
    (r.structure.safe_mode && !onFile ? str(r.source.name) : '');
  const command = "lens inspect -- '" + path.replaceAll("'", "'\\''") + "'";
  const total =
    num(r.stats.params) || layers.reduce((v, l) => v + num(l.params), 0);
  const groups = new Map<string, Data[]>();
  for (const l of filtered) {
    const name = str(l.name);
    const key = group && !q ? name.replace(/(^|\.)\d+(?=\.|$)/g, '$1*') : name;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(l);
  }
  const rows = [...groups].flatMap(([name, items]): Data[] =>
    items.length === 1
      ? items
      : [
          {
            name,
            group: items.length,
            params: items.reduce((v, l) => v + num(l.params), 0),
          },
          ...(open.includes(name) ? items : []),
        ],
  );
  return (
    <>
      {state.query?.path_filter && (
        <button onClick={() => update({ query: {} })}>
          {state.query.path_filter} ×
        </button>
      )}
      <div className="lv-tools">
        <b>{fmt(indexed ? window?.count : filtered.length)} tensors</b>
        <Search
          value={q}
          change={(search) => change({ search, cursor: undefined })}
          placeholder="Find a layer or tensor"
        />
        <Choose
          label={indexed ? 'Name A–Z' : 'Report order'}
          items={['Name Z–A', 'Most parameters']}
          value={order}
          change={(order) => change({ order, cursor: undefined })}
        />
        {view.nonfinite && (
          <button onClick={() => change({ nonfinite: false })}>
            Nonfinite values ×
          </button>
        )}
        <label>
          <input
            type="checkbox"
            checked={group}
            onChange={() => change({ grouped: !group })}
          />{' '}
          Group repeated blocks
        </label>
        <button
          disabled={!filtered.length}
          onClick={() => csv(filtered, 'layers')}
        >
          {indexed ? 'Current page CSV ↓' : 'CSV ↓'}
        </button>
      </div>
      {(busy || error || recovered) && (
        <p role="status">{busy ? 'Loading…' : error || recovered}</p>
      )}
      {window && (
        <Pager
          description={
            fmt(filtered.length) +
            ' in this window · ' +
            scope(r, obj(r.coverage.layers))
          }
          prev={
            !!window.previous &&
            (() =>
              change({ cursor: window.previous, revision: window.revision }))
          }
          next={
            !!window.next &&
            (() => change({ cursor: window.next, revision: window.revision }))
          }
        />
      )}
      {!!r.structure.safe_mode && (
        <div className="lv-notice">
          <b>Safe mode · read without running code</b>
          <p>
            Only saved metadata and readable tensors are shown. Activations and
            executable code are unavailable.
          </p>
          {path && (
            <div className="lv-tools">
              <code>{command}</code>
              <button onClick={() => navigator.clipboard.writeText(command)}>
                Copy command
              </button>
            </div>
          )}
        </div>
      )}
      <div className="lv-pair">
        <div className="lv-card lv-list">
          <div className="lv-row lv-layer">
            <b>Layer</b>
            <b>Shape</b>
            <b>Dtype</b>
            <b>Params</b>
            <b>Share</b>
          </div>
          <WindowList
            count={rows.length}
            scroll={view.scroll ?? 0}
            onScroll={(scroll) => change({ scroll })}
            render={(i) => {
              const l = rows[i],
                name = str(l.name),
                expanded = open.includes(name);
              return (
                <button
                  className="lv-row lv-layer"
                  title={name}
                  aria-pressed={current === l}
                  onClick={() =>
                    l.group
                      ? change({
                          open: expanded
                            ? open.filter((k) => k !== name)
                            : [...open, name],
                          scroll: view.scroll,
                        })
                      : update({ field: name })
                  }
                >
                  <code>
                    {l.group
                      ? (expanded ? '▾ ' : '▸ ') + name + ' ×' + fmt(l.group)
                      : name}
                  </code>
                  <span>{fmt(l.shape)}</span>
                  <span>{fmt(l.dtype)}</span>
                  <span>{fmt(l.params)}</span>
                  <span>
                    {total && l.params != null
                      ? ((100 * num(l.params)) / total).toFixed(2) + '%'
                      : '—'}
                  </span>
                </button>
              );
            }}
          />
          <div className="lv-tools lv-pager">
            <b>Total · {fmt(r.stats.tensors ?? embedded.length)} tensors</b>
            <span>{fmt(r.stats.params)} parameters</span>
          </div>
        </div>
        <div>
          {current && (
            <div className="lv-card">
              <h2>
                <code>{fmt(current.name)}</code>
              </h2>
              <p>
                {fmt(current.dtype)} · {fmt(current.shape)} ·{' '}
                {fmt(current.params)} values
              </p>
              {current.path != null &&
                (onFile ? (
                  <button
                    className="lv-link"
                    onClick={() => onFile(str(current.path))}
                  >
                    {fmt(current.path)} →
                  </button>
                ) : (
                  <p>{fmt(current.path)}</p>
                ))}
              {Object.keys(stats).length ? (
                <>
                  <Histogram
                    key={str(current.name)}
                    data={stats.histogram}
                    name="Weight distribution"
                  />
                  <Measures data={stats} />
                  <Facts items={obj(stats.coverage)} />
                </>
              ) : (
                <p>
                  {str(current.reason) || 'Values unavailable in this report'}
                </p>
              )}
            </div>
          )}
          {!!r.structure.safe_mode && (
            <div className="lv-card">
              <h2>Found in the pickle</h2>
              <Facts
                items={{
                  Classes: r.structure.classes,
                  Steps: r.structure.steps,
                  Complete: r.structure.metadata_complete,
                  'Unsupported opcode': r.structure.unsupported_opcode,
                }}
              />
            </div>
          )}
        </div>
      </div>
    </>
  );
}
