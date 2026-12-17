import { useMemo, useState } from 'react';

import {
  MagnifyingGlassIcon,
  ChevronRightIcon,
} from '@heroicons/react/24/outline';

import { MediaPreview } from './MediaPreview';
import {
  caption,
  difference,
  format,
  labelShare,
  type Measure,
  type Profile,
} from './profile';
import './profile.css';

export function Meter({
  field,
  large = false,
}: {
  field: Measure;
  large?: boolean;
}) {
  const [hover, setHover] = useState<number>();
  const peak = Math.max(1, ...field.bins);
  if (!field.bins.length) return null;
  const step = large ? 1 : Math.max(1, Math.ceil(field.bins.length / 32));
  const bars = field.bins.filter((_, i) => !(i % step));
  const values = bars.map((v, i) =>
    step === 1 ? v : Math.max(...field.bins.slice(i * step, (i + 1) * step)),
  );
  return (
    <div className={large ? 'mp-plot' : 'mp-spark'}>
      {large && (
        <div className="mp-key">
          {hover === undefined
            ? field.coverage
            : field.ranges[hover] + ' · ' + format(values[hover])}
        </div>
      )}
      <div className="mp-bars" onMouseLeave={() => setHover(undefined)}>
        {values.map((v, i) => (
          <span
            key={i}
            title={field.ranges[i * step] + ' · ' + format(v)}
            onMouseEnter={() => setHover(i)}
          >
            <i
              style={{ height: v ? Math.max(2, (v * 100) / peak) + '%' : 0 }}
            />
          </span>
        ))}
      </div>
      {large && (
        <div className="mp-axis">
          <span>{field.ranges[0]?.split(' – ')[0]}</span>
          <span>{field.ranges.at(-1)?.split(' – ').at(-1)}</span>
        </div>
      )}
    </div>
  );
}

function Inspect({ field, previous }: { field: Measure; previous?: Measure }) {
  const shared =
    previous && field.shape === previous.shape && field.type === previous.type;
  return (
    <aside className="mp-detail">
      <div className="mp-title">{field.name}</div>
      <div className="mp-small">
        {[field.type, field.shape].filter(Boolean).join(' · ')}
      </div>
      <Meter field={field} large />
      {previous && !shared && (
        <div className="mp-note">Shape or type changed</div>
      )}
      <div className="mp-values">
        {shared && (
          <div>
            <span>Statistic</span>
            <span>Before</span>
            <span>Current</span>
          </div>
        )}
        {Object.entries(field.stats).map(([k, v]) => (
          <div key={k}>
            <span>{k === 'zero_pct' ? 'Zero (%)' : caption(k)}</span>
            {shared && <span>{format(previous.stats[k])}</span>}
            <b>{format(v)}</b>
          </div>
        ))}
      </div>
    </aside>
  );
}

export function ProfilePanel({
  profile,
  previous,
  selected,
  select,
  openExamples,
}: {
  profile: Profile;
  previous?: Profile;
  selected?: string;
  select: (key: string) => void;
  openExamples?: (label: string, split: string) => void;
}) {
  const [q, setQ] = useState('');
  const [sort, setSort] = useState('');
  const [descending, reverse] = useState(true);
  const [split, chooseSplit] = useState('All rows');
  const model = profile.kind === 'models';
  const fields = profile.fields;
  const old = useMemo(
    () => new Map(previous?.fields.map((f) => [f.name, f])),
    [previous],
  );
  const filtered = useMemo(() => {
    const rows = fields.filter((f) =>
      (f.name + ' ' + f.type + ' ' + f.shape)
        .toLowerCase()
        .includes(q.trim().toLowerCase()),
    );
    if (!sort) return rows;
    return rows.sort((a, b) => {
      const x = sort === 'name' ? a.name : a.stats[sort],
        y = sort === 'name' ? b.name : b.stats[sort];
      if (x == null) return y == null ? 0 : 1;
      if (y == null) return -1;
      return (
        (descending ? -1 : 1) *
        (typeof x === 'number' && typeof y === 'number'
          ? x - y
          : String(x).localeCompare(String(y)))
      );
    });
  }, [fields, q, sort, descending]);
  const [limit, more] = useState(100);
  const current = filtered.find((f) => f.name === selected) ?? filtered[0];
  const labels = profile.labels.filter((l) => l.split === split);
  const columns = [
    'mean',
    model ? 'l2' : 'missing',
    'median',
    'std',
    'elements',
    'bytes',
    'empty (%)',
    'contribution',
    'drop',
    'count',
    'pixels',
    'operator',
    'peak',
    'rms',
    'width',
    'height',
    'duration_s',
    'direct_parameters',
    'input',
  ]
    .filter((k) => fields.some((f) => f.stats[k] != null))
    .slice(0, previous ? 2 : 3);
  const shape = fields.some((f) => f.shape);
  const bars = fields.some((f) => f.bins.length);
  const names = new Set(fields.map((f) => f.name));
  const removed = previous?.fields.filter((f) => !names.has(f.name)) ?? [];
  function order(k: string, title: string) {
    return (
      <button
        type="button"
        onClick={() => {
          reverse(k === sort ? !descending : k !== 'name');
          setSort(k);
        }}
      >
        {title}
        {sort === k ? (descending ? ' ↓' : ' ↑') : ''}
      </button>
    );
  }
  return (
    <div className="mp">
      <div className="mp-facts">
        {profile.facts.map(([k, v]) => (
          <div key={k}>
            <span>{k}</span>
            <strong>{v}</strong>
          </div>
        ))}
      </div>
      {profile.media && <MediaPreview data={profile.media} />}
      {profile.labels.length > 0 && (
        <div className="mp-balance">
          <div className="mp-line">
            <b>Label distribution</b>
            <div className="mp-options">
              {Array.from(new Set(profile.labels.map((l) => l.split))).map(
                (s) => (
                  <button
                    type="button"
                    key={s}
                    onClick={() => chooseSplit(s)}
                    aria-pressed={split === s}
                  >
                    {s}
                  </button>
                ),
              )}
            </div>
          </div>
          <div className="mp-classes">
            {labels.map((l, i) => {
              const past = previous?.labels.find(
                (p) => p.split === split && p.label === l.label,
              );
              const delta =
                past && past.total && l.total
                  ? 100 * (l.count / l.total - past.count / past.total)
                  : null;
              return (
                <button
                  type="button"
                  key={i}
                  disabled={!openExamples}
                  onClick={() => openExamples?.(l.label, split)}
                >
                  <span>
                    <i className="mp-dot" />
                    {l.label}
                  </span>
                  <span className="mp-track">
                    <i style={{ width: labelShare(l.count, l.total) }} />
                  </span>
                  <b>{format(l.count)}</b>
                  <span>{labelShare(l.count, l.total)}</span>
                  {delta != null && (
                    <span>
                      {delta > 0 ? '+' : ''}
                      {delta.toFixed(2)} pp
                    </span>
                  )}
                  {openExamples && <ChevronRightIcon width={14} />}
                </button>
              );
            })}
          </div>
          {previous && !previous.labels.some((l) => l.split === split) && (
            <div className="mp-small">
              Split missing in the comparison version
            </div>
          )}
          {labels[0] && (
            <div className="mp-small">
              {format(labels[0].total)} labeled · {format(labels[0].missing)}{' '}
              missing
            </div>
          )}
        </div>
      )}
      <div className="mp-line">
        <b>
          {profile.title}{' '}
          <small>{filtered.length.toLocaleString('en-US')}</small>
        </b>
        {fields.length > 1 && (
          <label className="mp-search">
            <MagnifyingGlassIcon width={15} />
            <input
              aria-label="Filter profile"
              placeholder={
                model
                  ? 'Find a tensor or operation'
                  : profile.title === 'Columns'
                    ? 'Find a column'
                    : 'Find a measurement'
              }
              type="search"
              value={q}
              onChange={(e) => setQ(e.target.value)}
            />
          </label>
        )}
      </div>
      {current ? (
        <div className="mp-grid">
          <div className="mp-table">
            <table data-model={model}>
              <thead>
                <tr>
                  <th>
                    {order(
                      'name',
                      model || profile.title !== 'Columns' ? 'Name' : 'Column',
                    )}
                  </th>
                  <th>{shape ? 'Shape' : 'Type'}</th>
                  {bars && <th>Distribution</th>}
                  {columns.map((k) => (
                    <th key={k}>{order(k, k === 'l2' ? 'L2' : caption(k))}</th>
                  ))}
                  {previous && <th>Change</th>}
                </tr>
              </thead>
              <tbody>
                {filtered.slice(0, limit).map((field, index) => (
                  <tr
                    key={index}
                    data-selected={current === field}
                    onClick={() => select(field.name)}
                  >
                    <td>
                      <button type="button" title={field.name}>
                        {field.name}
                      </button>
                    </td>
                    <td>{shape ? field.shape : field.type}</td>
                    {bars && (
                      <td>
                        <Meter field={field} />
                      </td>
                    )}
                    {columns.map((k) => (
                      <td key={k}>
                        {format(field.stats[k])}
                        {field.stats.units === 'characters' &&
                        ['mean', 'median', 'std'].includes(k)
                          ? ' ch'
                          : ''}
                      </td>
                    ))}
                    {previous && (
                      <td>{difference(field, old.get(field.name))}</td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
            {limit < filtered.length && (
              <button
                type="button"
                className="mp-more"
                onClick={() => more(limit + 100)}
              >
                Show more
              </button>
            )}
          </div>
          <Inspect
            key={current.name}
            field={current}
            previous={old.get(current.name)}
          />
        </div>
      ) : (
        <div className="mp-note">Try another search.</div>
      )}
      {removed.length > 0 && (
        <div className="mp-note">
          Removed · {removed.map((f) => f.name).join(', ')}
        </div>
      )}
    </div>
  );
}
