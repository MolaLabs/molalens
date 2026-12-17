import { useState } from 'react';
import {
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
  type Data,
  type PanelProps,
} from './core';

export function Checks({
  checks,
  command,
  inspect,
}: {
  inspect?: (name: string) => (() => void) | undefined;
  checks: Data[];
  command?: string;
}) {
  return (
    <>
      <div className="lv-card">
        {!checks.length && <p>No checks recorded</p>}
        {checks.map((c, i) => (
          <div key={i} className="lv-result">
            <span data-status={str(c.status)}>{fmt(c.status)}</span>
            <div>
              <b>{fmt(c.name)}</b>
              <p>{str(c.message)}</p>
            </div>
            {num(c.count) > 0 && inspect?.(str(c.name)) && (
              <button className="lv-link" onClick={inspect(str(c.name))}>
                Show examples →
              </button>
            )}
          </div>
        ))}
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
export function ModelView({ report: r, state, update, onFile }: PanelProps) {
  const [q, setQ] = useState(''),
    [group, setGroup] = useState(true),
    [open, setOpen] = useState<string[]>([]);
  const layers = list(r.structure.layers),
    filtered = layers.filter(
      (l) =>
        (!state.query?.path_filter || l.path === state.query.path_filter) &&
        matches(str(l.name) + ' ' + str(l.path), q),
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
        <b>{fmt(layers.length)} tensors</b>
        <Search value={q} change={setQ} placeholder="Find a layer or tensor" />
        <label>
          <input
            type="checkbox"
            checked={group}
            onChange={() => setGroup(!group)}
          />{' '}
          Group repeated blocks
        </label>
        <button onClick={() => csv(filtered, 'layers')}>CSV ↓</button>
      </div>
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
                      ? setOpen(
                          expanded
                            ? open.filter((k) => k !== name)
                            : [...open, name],
                        )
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
            <b>Total · {fmt(layers.length)} tensors</b>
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
                <p>Values unavailable in this report</p>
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
