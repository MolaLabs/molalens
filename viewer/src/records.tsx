import { useState } from 'react';
import {
  Search,
  WindowList,
  fmt,
  list,
  matches,
  num,
  obj,
  str,
  strings,
  unique,
  type Data,
  type PanelProps,
} from './core';
import { usePage } from './page';
import type { Report } from './schema';

function schema(report: Report, rows: Data[]) {
  return unique([
    ...list(report.structure.fields).map((f) => str(f.name)),
    ...rows.flatMap((r) => Object.keys(obj(r.values))),
  ]);
}

export function affectedColumns(report: Report, issue: string) {
  if (issue !== 'empty value') return [];
  return list(report.stats.columns)
    .filter((c) => num(c.missing) > 0)
    .map((c) => str(c.name))
    .filter(Boolean);
}

function missing(row: Data) {
  const names = new Set(strings(obj(row.stats).missing));
  if (strings(row.issues).includes('empty value')) {
    for (const [k, v] of Object.entries(obj(row.values)))
      if (v == null || v === '') names.add(k);
  }
  return names;
}

function sourceOrder(a: Data, b: Data) {
  return (
    str(a.path).localeCompare(str(b.path)) ||
    num(obj(a.locator).row) - num(obj(b.locator).row)
  );
}

function identifier(report: Report, fields: string[]) {
  const id = str(obj(report.spec.confirmed).id ?? report.spec.id);
  return (
    fields.find((k) => k === id) ?? fields.find((k) => /^(?:.*_)?id$/i.test(k))
  );
}

export function useFields(props: PanelProps, rows: Data[]) {
  const { state, report, update } = props;
  const fields = schema(report, rows);
  const id = identifier(report, fields);
  const issue = state.query?.issue;
  const affected = issue ? affectedColumns(report, issue) : [];
  const first =
    issue && state.issueField && fields.includes(state.issueField)
      ? state.issueField
      : affected.length === 1
        ? affected[0]
        : undefined;
  const view = unique([
    id ?? '',
    first ?? '',
    ...fields.filter((k) => !state.rowFields?.hidden?.includes(k)),
  ]);
  const prompt = fields.find((k) => /^(prompt|question|query)$/i.test(k));
  const reading = !!prompt && state.rowFields?.mode !== 'table';
  return {
    fields,
    view,
    id,
    first,
    reading,
    prompt,
    change: (patch: PanelProps['state']['rowFields']) =>
      update({ rowFields: { ...state.rowFields, ...patch } }),
  };
}
type Fields = ReturnType<typeof useFields>;

export function ColumnPicker({ config }: { config: Fields }) {
  const { fields, view, id, first, prompt, reading, change } = config;
  const [query, setQuery] = useState('');
  const shown = fields.filter((k) => matches(k, query));
  if (!fields.length) return null;
  return (
    <>
      {prompt && (
        <button onClick={() => change({ mode: reading ? 'table' : 'reader' })}>
          {reading ? 'Table' : 'Read prompts'}
        </button>
      )}
      {!reading && (
        <details
          className="lv-picker"
          onBlur={(e) => {
            if (!e.currentTarget.contains(e.relatedTarget))
              e.currentTarget.open = false;
          }}
          onKeyDown={(e) => {
            if (e.key === 'Escape') {
              e.currentTarget.open = false;
              e.currentTarget.querySelector('summary')?.focus();
            }
          }}
        >
          <summary>Columns · {view.length}</summary>
          <div className="lv-card">
            <Search
              placeholder="Find a column"
              value={query}
              change={setQuery}
            />
            <div className="lv-options">
              {shown.map((k) => (
                <label key={k}>
                  <input
                    type="checkbox"
                    checked={view.includes(k)}
                    disabled={
                      k === id ||
                      k === first ||
                      (view.length === 1 && view[0] === k)
                    }
                    onChange={(e) => {
                      const keep = e.target.checked
                        ? [...view, k]
                        : view.filter((x) => x !== k);
                      change({
                        hidden: fields.filter((x) => !keep.includes(x)),
                      });
                    }}
                  />
                  <code>{k}</code>
                </label>
              ))}
              {!shown.length && <p>No matching columns</p>}
            </div>
            <button className="lv-link" onClick={() => change({ hidden: [] })}>
              Show all columns
            </button>
          </div>
        </details>
      )}
    </>
  );
}

function Grid({
  rows,
  row,
  view,
  select,
  scroll,
  onScroll,
  id,
}: {
  rows: Data[];
  row?: Data;
  view: string[];
  select: (row: Data) => void;
  scroll?: number;
  onScroll?: (top: number) => void;
  id?: string;
}) {
  const records = rows.map((r) => obj(r.values));
  const marked = rows.some((r) => strings(r.issues).length || missing(r).size);
  const widths = view.map((k) =>
    Math.min(
      240,
      Math.max(
        72,
        k.length * 7 + 8,
        ...records
          .slice(0, 15)
          .map((r) => Math.min(154, fmt(r[k]).length * 7 + 6)),
      ),
    ),
  );
  const numeric = view.map(
    (k) =>
      records.some((r) => typeof r[k] === 'number') &&
      records.every((r) => r[k] == null || typeof r[k] === 'number'),
  );
  const style = {
    gridTemplateColumns:
      (marked ? '20px ' : '') +
      widths.map((w) => 'minmax(' + w + 'px,1fr)').join(' '),
  };
  const minimum =
    widths.reduce((sum, w) => sum + w + 10, 20) + (marked ? 30 : 0);
  return (
    <div className="lv-card lv-list lv-records">
      <WindowList
        minWidth={minimum}
        header={
          <div
            className="lv-row lv-field-header"
            style={{ ...style, minWidth: minimum }}
          >
            {marked && <b aria-label="Issues" />}
            {view.map((k, j) => (
              <b
                key={k}
                className={k === id ? 'lv-id' : numeric[j] ? 'lv-number' : ''}
                title={k}
              >
                {k}
              </b>
            ))}
          </div>
        }
        count={rows.length}
        height={38}
        scroll={scroll}
        onScroll={onScroll}
        render={(i) => {
          const fields = missing(rows[i]),
            issues = strings(rows[i].issues);
          const problem = unique([...issues, ...fields]).join(' · ');
          return (
            <button
              className="lv-row"
              style={style}
              aria-pressed={row === rows[i]}
              onClick={() => select(rows[i])}
            >
              {marked && (
                <span className="lv-missing" title={problem}>
                  {problem && (
                    <span role="img" aria-label={problem}>
                      !
                    </span>
                  )}
                </span>
              )}
              {view.map((k, j) => {
                const value = fields.has(k) ? 'Missing' : fmt(records[i][k]);
                return (
                  <span
                    key={k}
                    className={[
                      k === id ? 'lv-id' : '',
                      numeric[j] ? 'lv-number' : '',
                      fields.has(k) ? 'lv-missing' : '',
                    ].join(' ')}
                    title={value}
                  >
                    {value}
                  </span>
                );
              })}
            </button>
          );
        }}
      />
    </div>
  );
}

function RecordPanel({
  props,
  row,
  config,
  close,
}: {
  props: PanelProps;
  row: Data;
  config: Fields;
  close?: () => void;
}) {
  const values = obj(row.values),
    empty = missing(row);
  const where = obj(row.locator),
    index = where.row;
  const [q, setQ] = useState('');
  const fields = config.fields.filter((k) => Object.hasOwn(values, k));
  const long = fields.filter(
    (k) =>
      k === config.prompt ||
      /^(reference|answer|response|expected_output|completion|context)$/i.test(
        k,
      ),
  );
  const order = config.reading
    ? unique([config.prompt ?? '', ...long, ...fields])
    : fields;
  return (
    <section className="lv-card lv-inspector">
      <div className="lv-tools">
        <b>{index != null ? 'Source row ' + fmt(index) : 'Record'}</b>
        {row.path != null &&
          (props.onFile ? (
            <button
              className="lv-link"
              onClick={() => props.onFile?.(str(row.path), where)}
            >
              {fmt(row.path)}
            </button>
          ) : (
            <code>{fmt(row.path)}</code>
          ))}
        <button
          title="Copy source path"
          onClick={() => navigator.clipboard.writeText(str(row.path))}
        >
          Copy path
        </button>
        <button
          onClick={() => navigator.clipboard.writeText(JSON.stringify(values))}
        >
          Copy JSON
        </button>
        {close && (
          <button onClick={close} aria-label="Close record">
            ×
          </button>
        )}
      </div>
      {!!strings(row.issues).length && (
        <div className="lv-empty-field">
          {strings(row.issues).join(' · ')}
          {empty.size ? ' · ' + [...empty].join(', ') : ''}
        </div>
      )}
      {fields.length > 12 && (
        <Search placeholder="Find a field" value={q} change={setQ} />
      )}
      <dl className="lv-fields">
        {order
          .filter((k) => matches(k, q))
          .map((k) => (
            <div
              key={k}
              className={
                (config.reading && long.includes(k)) ||
                fmt(values[k]).length > 80
                  ? 'lv-long'
                  : ''
              }
            >
              <dt>{k}</dt>
              <dd className={empty.has(k) ? 'lv-missing' : ''}>
                {empty.has(k) ? 'Missing' : fmt(values[k])}
              </dd>
            </div>
          ))}
      </dl>
      <details>
        <summary>Source details</summary>
        <code>{fmt(row.id)}</code>
        <p>{fmt(where)}</p>
      </details>
    </section>
  );
}

export function RecordTable({
  props,
  row,
  rows,
  select,
  config,
}: {
  props: PanelProps;
  row?: Data;
  rows: Data[];
  select: (r: Data) => void;
  config: Fields;
}) {
  const { state, update } = props;
  const selected = row && (
    <RecordPanel
      props={props}
      row={row}
      config={config}
      close={
        config.reading
          ? undefined
          : () =>
              update({
                selection: undefined,
                rowFields: { ...state.rowFields, closed: true },
              })
      }
    />
  );
  const choose = (r: Data) =>
    update({
      selection: str(r.id),
      rowFields: { ...state.rowFields, closed: false },
    });
  const scrolling = {
    scroll: state.scroll,
    onScroll: (scroll: number) => update({ scroll }),
  };
  if (config.reading && config.prompt) {
    const prompt = config.prompt;
    return (
      <div className="lv-reader">
        <div className="lv-card lv-list">
          <WindowList
            {...scrolling}
            count={rows.length}
            height={62}
            render={(i) => (
              <button
                className="lv-row lv-prompt"
                aria-pressed={rows[i] === row}
                onClick={() => select(rows[i])}
              >
                <small>
                  {config.id
                    ? fmt(obj(rows[i].values)[config.id])
                    : 'Row ' + fmt(obj(rows[i].locator).row)}
                </small>
                <span>{fmt(obj(rows[i].values)[prompt])}</span>
              </button>
            )}
          />
        </div>
        {selected}
      </div>
    );
  }
  return (
    <>
      <Grid
        rows={rows}
        row={state.rowFields?.closed ? undefined : row}
        view={config.view}
        id={config.id}
        select={choose}
        {...scrolling}
      />
      {!state.rowFields?.closed && selected}
    </>
  );
}

export function RowPreview(props: PanelProps) {
  const { window } = usePage(props, {});
  const rows = [...(window?.items ?? props.report.previews)]
    .sort(sourceOrder)
    .slice(0, 5);
  const fields = schema(props.report, rows);
  const view = unique([identifier(props.report, fields) ?? '', ...fields]);
  if (!view.length || !rows.length) return null;
  const open = (row?: Data) =>
    props.update({
      tab: 'Rows',
      query: {},
      selection: row ? str(row.id) : undefined,
      scroll: 0,
      rowFields: { ...props.state.rowFields, closed: false },
    });
  return (
    <section>
      <div className="lv-tools">
        <h2>Preview</h2>
        <button className="lv-link" onClick={() => open()}>
          Open preview →
        </button>
      </div>
      <Grid
        rows={rows}
        view={view}
        id={identifier(props.report, view)}
        select={open}
      />
    </section>
  );
}

export function ColumnValues({
  column: c,
  props,
}: {
  column: Data;
  props: PanelProps;
}) {
  const { window } = usePage(props, {});
  const k = str(c.name),
    rows = window?.items ?? props.report.previews;
  const sample = obj(props.report.coverage.sample);
  const complete =
    sample.complete === true &&
    sample.processed === rows.length &&
    (!window || window.count === rows.length);
  const valid = rows.filter((r) => obj(r.values)[k] != null);
  const frequencies = new Map<string, Data[]>();
  for (const row of valid) {
    const key = JSON.stringify(obj(row.values)[k]);
    const group = frequencies.get(key);
    if (group) group.push(row);
    else frequencies.set(key, [row]);
  }
  const examples = complete && frequencies.size <= 10;
  const fixed = c.units === 'characters' && c.min != null && c.min === c.max;
  if (!frequencies.size || (!examples && !fixed)) return null;
  return (
    <div className="lv-frequencies">
      <b>{examples ? 'Values' : 'Examples'}</b>
      {[...frequencies].slice(0, examples ? 10 : 4).map(([v, group]) => (
        <button
          className="lv-row"
          key={v}
          onClick={() =>
            props.update({
              tab: 'Rows',
              selection: str(group[0].id),
              query:
                group.length > 1 && typeof obj(group[0].values)[k] === 'number'
                  ? {
                      column: k,
                      low: num(obj(group[0].values)[k]),
                      high: num(obj(group[0].values)[k]),
                      high_inclusive: true,
                    }
                  : {},
              rowFields: { ...props.state.rowFields, closed: false },
              scroll: 0,
            })
          }
        >
          <code>
            {typeof obj(group[0].values)[k] === 'string'
              ? fmt(obj(group[0].values)[k])
              : v}
          </code>
          <span>{examples ? fmt(group.length) : 'Open row'} →</span>
        </button>
      ))}
    </div>
  );
}
