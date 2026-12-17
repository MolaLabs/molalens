import { useEffect, useRef, useState, useMemo } from 'react';

import {
  ChevronLeftIcon,
  ChevronRightIcon,
  MagnifyingGlassIcon,
  ArrowTopRightOnSquareIcon,
} from '@heroicons/react/24/outline';

import { NO_VALUE, dict, list, word, format, type RecordValue } from './profile';
import './examples.css';
type Navigate = (patch: Record<string, string>, replace?: boolean) => void;

type Props = { data: RecordValue; params: URLSearchParams; go: Navigate };
export function Search({
  value,
  placeholder,
  change,
}: {
  value: string;
  placeholder: string;
  change: (v: string) => void;
}) {
  return (
    <label className="search">
      <MagnifyingGlassIcon />
      <input
        type="search"
        aria-label={placeholder}
        placeholder={placeholder}
        value={value}
        onChange={(e) => change(e.target.value)}
      />
    </label>
  );
}
function Pairs({ data }: { data: RecordValue }) {
  return (
    <div className="pairs">
      {Object.entries(data).map(([k, v]) => (
        <div key={k}>
          <span>{k}</span>
          <b>{format(v)}</b>
        </div>
      ))}
    </div>
  );
}
function Prediction({
  data,
  pred,
  local,
}: {
  data: RecordValue;
  pred: RecordValue;
  local?: boolean;
}) {
  const effects = Object.entries(dict(pred.effects));
  const peak = Math.max(
    ...effects.map(([, v]) => Math.abs(Number(v))),
    0.00001,
  );
  return (
    <>
      {local ? (
        <a
          className="jump"
          href={'?id=' + encodeURIComponent(word(data.modelId))}
        >
          {word(data.evaluation)}
          <ArrowTopRightOnSquareIcon />
        </a>
      ) : (
        <div className="jump">{word(data.evaluation)}</div>
      )}
      <Pairs
        data={{
          'Class score': format(pred.score),
          Decision: Number(pred.score) >= 0.5 ? 'true' : 'false',
          Baseline: pred.baseline,
        }}
      />
      <div className="fine">Feature contributions · log odds</div>
      {effects.map(([k, v]) => (
        <div className="effect" key={k}>
          <span>{k}</span>
          <span>
            {Number(v) > 0 ? '+' : ''}
            {format(v)}
          </span>
          <div>
            <i
              style={{
                width: (Math.abs(Number(v)) / peak) * 50 + '%',
                ...(Number(v) < 0
                  ? { right: '50%', background: '#ef9970' }
                  : { left: '50%' }),
              }}
            />
          </div>
        </div>
      ))}
    </>
  );
}
export function Examples({
  data,
  params,
  go,
  local,
}: Props & { local?: boolean }) {
  const q = params.get('q') || '',
    label = params.get('label') || '',
    split = params.get('split') || '',
    status = params.get('status') || '';
  const target = word(data.target),
    group = word(data.split),
    columns = Object.keys(dict(data.columns));
  const items = useMemo(() => {
    const ids = list(data.rowIds),
      predictions = dict(data.predictions);
    return list(data.examples).map((obj, i) => {
      const row = dict(obj),
        id = word(ids[i]) || String(i + 1),
        pred = dict(predictions[id]);
      const known =
        typeof pred.score === 'number' && typeof row[target] === 'boolean';
      const miss = known && Number(pred.score) >= 0.5 !== row[target];
      return {
        id,
        row,
        pred,
        status: !known
          ? ''
          : !miss
            ? 'Correct'
            : row[target]
              ? 'False negative'
              : 'False positive',
        search: Object.values(row).map(word).join(' ').toLowerCase(),
      };
    });
  }, [data, target]);
  const all = items.filter(
    (x) =>
      (!label ||
        (label === ':null'
          ? x.row[target] == null
          : word(x.row[target]) === label)) &&
      (!split || word(x.row[group]) === split) &&
      (!status || x.status === status) &&
      (!q || x.search.includes(q.toLowerCase()) || x.id === q),
  );
  const row = params.get('row');
  const at = Math.max(
    0,
    all.findIndex((item) => item.id === row),
  );
  const chosen = all[at],
    page = Math.floor(at / 50) * 50;
  const filter = (key: string, v: string) => go({ [key]: v, row: '' }, true);
  function choices(key: string, title: string, v: string, options: string[]) {
    return (
      <select
        value={v}
        aria-label={title}
        onChange={(e) => filter(key, e.target.value)}
      >
        <option value="">{title}</option>
        {options.map((s) => (
          <option key={s} value={s}>
            {s === ':null' ? 'Missing' : s}
          </option>
        ))}
      </select>
    );
  }
  return (
    <div className="mp-examples sample">
      <div className="tools">
        <Search
          value={q}
          placeholder="Search examples"
          change={(v) => filter('q', v)}
        />
        {target &&
          choices('label', 'All labels', label, [
            ...list(dict(data.labels).counts).map((o) => word(dict(o).value)),
            ':null',
          ])}
        {group &&
          choices(
            'split',
            'All splits',
            split,
            list(data.splits).map((o) => word(dict(o).name)),
          )}
        {data.predictions != null &&
          choices('status', 'Predictions', status, [
            'Correct',
            'False negative',
            'False positive',
          ])}
        {!!(label || q || split || status) && (
          <button
            className="quiet"
            onClick={() =>
              go({ label: '', q: '', split: '', status: '', row: '' })
            }
          >
            Clear
          </button>
        )}
      </div>
      <div className="line">
        <small>
          {format(all.length)} matches in {format(items.length)} examples ·{' '}
          {format(data.rows)} total rows
        </small>
        {chosen && (
          <div className="pager">
            <button
              className="icon"
              aria-label="Previous page"
              disabled={!page}
              onClick={() => go({ row: all[page - 50].id })}
            >
              <ChevronLeftIcon />
            </button>
            {page + 1}–{Math.min(page + 50, all.length)}
            <button
              className="icon"
              aria-label="Next page"
              disabled={page + 50 >= all.length}
              onClick={() => go({ row: all[page + 50].id })}
            >
              <ChevronRightIcon />
            </button>
          </div>
        )}
      </div>
      <div className="fine">
        {word(data.sampling)}
        {data.predictions != null
          ? ' · Scores are available for test rows. Class threshold 0.5.'
          : ''}
      </div>
      {chosen ? (
        <div className="sample-grid">
          <div className="records" key={page}>
            <table>
              <thead>
                <tr>
                  <th>Row</th>
                  {data.predictions != null && <th>Prediction</th>}
                  {columns.map((c) => (
                    <th key={c}>{c}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {all.slice(page, page + 50).map((x) => (
                  <tr
                    key={x.id}
                    onClick={() => go({ row: x.id }, true)}
                    aria-selected={x === chosen}
                  >
                    <td>
                      <button>{x.id}</button>
                    </td>
                    {data.predictions != null && (
                      <td
                        className={x.status.startsWith('False') ? 'warn' : ''}
                      >
                        {x.status || NO_VALUE}
                      </td>
                    )}
                    {columns.map((c) => (
                      <td key={c} title={word(x.row[c])}>
                        {format(x.row[c])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <aside className="inspector">
            <strong>Row {chosen.id}</strong>
            {chosen.pred.score != null && (
              <Prediction data={data} pred={chosen.pred} local={local} />
            )}
            <Pairs data={chosen.row} />
          </aside>
        </div>
      ) : (
        <div className="blank">Try another search or clear the filters.</div>
      )}
    </div>
  );
}

const uri = (v: unknown) =>
  typeof v === 'string' && /^data:image\/(png|jpeg);base64,/.test(v)
    ? v
    : undefined;
function Mask({
  src,
  color,
  alpha,
}: {
  src: string;
  color: string;
  alpha: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const img = new Image();
    img.onload = () => {
      const el = ref.current,
        ctx = el?.getContext('2d');
      if (!el || !ctx || img.width * img.height > 4000000) return;
      el.width = img.width;
      el.height = img.height;
      ctx.drawImage(img, 0, 0);
      if (color) {
        const pixels = ctx.getImageData(0, 0, el.width, el.height),
          rgb = parseInt(color.slice(1), 16);
        const a = pixels.data;
        for (let i = 0; i < a.length; i += 4)
          if (((a[i] << 16) | (a[i + 1] << 8) | a[i + 2]) !== rgb) a[i + 3] = 0;
        ctx.putImageData(pixels, 0, 0);
      }
    };
    img.src = src;
    return () => {
      img.onload = null;
    };
  }, [src, color]);
  return <canvas ref={ref} style={{ opacity: alpha }} />;
}
export function Vision({ data, params, go }: Props) {
  const [alpha, opacity] = useState(0.48);
  const [color, isolate] = useState('');
  const q = params.get('q') || '',
    flag = params.get('flag') || '';
  const items = list(data.examples)
    .map(dict)
    .filter(
      (x) =>
        (!flag || list(x.issues).length) &&
        (!q ||
          [x.id, ...list(x.dialogue).flat()]
            .map(word)
            .join(' ')
            .toLowerCase()
            .includes(q.toLowerCase())),
    );
  const selected =
    items.find((x) => word(x.row) === params.get('row')) || items[0];
  const classes = list(dict(data.masks).classes).map(dict);
  return (
    <div className="mp-examples">
      <div className="tools">
        <Search
          placeholder="Find an image or phrase"
          value={q}
          change={(v) => go({ q: v }, true)}
        />
        <button
          aria-pressed={!!flag}
          onClick={() => go({ flag: flag ? '' : '1', row: '' })}
        >
          Issues only
        </button>
        <small>
          {items.length} of {list(data.examples).length} previews ·{' '}
          {format(data.rows)} records
        </small>
      </div>
      {selected ? (
        <div className="vision">
          <div>
            <div className="stage">
              {uri(selected.image) ? (
                <img src={uri(selected.image)} alt={word(selected.id)} />
              ) : (
                <span>Image unavailable</span>
              )}
              {uri(selected.mask) && (
                <Mask
                  key={word(selected.row) + color}
                  src={uri(selected.mask)!}
                  color={color}
                  alpha={alpha}
                />
              )}
            </div>
            <div className="film">
              {items.map((x) => (
                <button
                  key={word(x.row)}
                  title={word(x.id)}
                  aria-pressed={selected === x}
                  onClick={() => go({ row: word(x.row) })}
                >
                  <img
                    src={uri(x.thumbnail) || uri(x.image)}
                    alt={word(x.id)}
                  />
                  {list(x.issues).length > 0 && <i />}
                </button>
              ))}
            </div>
          </div>
          <aside className="inspector">
            <strong>{word(selected.id)}</strong>
            <small>
              {format(selected.width)} × {format(selected.height)} ·{' '}
              {word(selected.mode)}
            </small>
            {list(selected.issues).length > 0 && (
              <p className="warn">
                {list(selected.issues).map(word).join(' · ')}
              </p>
            )}
            {list(selected.dialogue).map((msg, i) => (
              <div className="message" key={i}>
                <small>
                  {word(list(msg)[0]) === 'user' ? 'Prompt' : 'Response'}
                </small>
                <div>{word(list(msg)[1]) || NO_VALUE}</div>
              </div>
            ))}
            {uri(selected.mask) && (
              <>
                <label className="mask">
                  Mask opacity
                  <input
                    aria-label="Mask opacity"
                    type="range"
                    min="0"
                    max="1"
                    step=".01"
                    value={alpha}
                    onChange={(e) => opacity(+e.target.value)}
                  />
                  {Math.round(alpha * 100)}%
                </label>
                <div className="classes">
                  {classes.map((c) => (
                    <button
                      key={word(c.id)}
                      aria-pressed={color === c.color}
                      onClick={() =>
                        isolate(color === c.color ? '' : word(c.color))
                      }
                    >
                      <i style={{ backgroundColor: word(c.color) }} />
                      {word(c.name)}
                      <span>
                        {format(dict(selected.counts)[word(c.id)] ?? 0)} px
                      </span>
                    </button>
                  ))}
                </div>
              </>
            )}
          </aside>
        </div>
      ) : (
        <div className="blank">Try another phrase or include all images.</div>
      )}
    </div>
  );
}
