export const NO_VALUE = '—';

export type RecordValue = Record<string, unknown>;
export type Measure = {
  name: string;
  type: string;
  stats: Record<string, string | number>;
  bins: number[];
  ranges: string[];
  coverage: string;
  shape?: string;
};
export type Profile = {
  kind: 'models' | 'datasets';
  title: string;
  media?: RecordValue;
  fields: Measure[];
  facts: [string, string][];
  labels: {
    split: string;
    label: string;
    count: number;
    total: number;
    missing: number;
  }[];
};

export const dict = (v: unknown): RecordValue =>
  v && typeof v === 'object' && !Array.isArray(v) ? (v as RecordValue) : {};
export const list = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);
export const word = (v: unknown) =>
  typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean'
    ? String(v)
    : '';
export const format = (v: unknown) =>
  typeof v === 'number'
    ? v !== 0 && Math.abs(v) < 0.0001
      ? v.toExponential(3)
      : v.toLocaleString('en-US', { maximumFractionDigits: 5 })
    : word(v) || NO_VALUE;
export const labelShare = (n: number, total: number) =>
  total ? `${((100 * n) / total).toFixed(2)}%` : NO_VALUE;
const names = new Map([
  ['duration_s', 'Duration (s)'],
  ['preview_s', 'Preview (s)'],
  ['rms', 'RMS'],
  ['average_fps', 'Average FPS'],
  ['sample_rate_hz', 'Sample rate (Hz)'],
  ['l2', 'L2'],
  ['inf', 'Infinite'],
  ['nan', 'NaN'],
  ['std', 'Std. dev.'],
  ['zero_pct', 'Zero (%)'],
]);
export const caption = (s: string) =>
  names.get(s) ?? s.charAt(0).toUpperCase() + s.slice(1).replaceAll('_', ' ');

function measure(name: string, c: RecordValue, dist: RecordValue): Measure {
  const stats: Measure['stats'] = {};
  const shape = list(c.shape).map(word).join(' × ');
  const top = list(c.top).map(dict);
  const counts = list(dist.counts);
  const bins = (top.length ? top.map((t) => t.count) : counts)
    .slice(0, 512)
    .map((n) => (typeof n === 'number' && n >= 0 ? n : 0));
  const edges = list(dist.edges);
  const ranges = bins.map((_, i) =>
    top.length
      ? format(top[i].value)
      : format(edges[i]) + ' – ' + format(edges[i + 1]),
  );
  for (const [k, v] of Object.entries(c)) {
    if (
      [
        'type',
        'kind',
        'tensor',
        'top',
        'name',
        'dtype',
        'distribution',
        'signal',
        'feature',
      ].includes(k)
    )
      continue;
    if (typeof v === 'number' || typeof v === 'string') stats[k] = v;
  }
  const coverage = top.length
    ? 'Most frequent values'
    : word(dist.method) === 'sample'
      ? 'Sample · ' + format(dist.observations)
      : 'Full scan';
  return {
    name,
    type: word(c.dtype) || word(c.type) || word(c.kind),
    shape,
    stats,
    bins,
    ranges,
    coverage,
  };
}

/** Read the portable JSON only. A version never supplies executable markup. */
export function readProfile(input: unknown): Profile | null {
  const data = dict(input);
  if (data.schema !== 1) return null;
  const fields: Measure[] = [];
  const facts: Profile['facts'] = [];
  const labels: Profile['labels'] = [];
  const model = Array.isArray(data.rows);
  if (model) {
    const details = dict(data.details);
    for (const [k, v] of Object.entries(details))
      if (word(v)) facts.push([caption(k), format(v)]);
    const values = dict(data.values);
    for (const [i, row] of list(data.rows).entries()) {
      const r = dict(row);
      const name =
        word(r.tensor) ||
        word(r.feature) ||
        word(r.name) ||
        word(r.module) ||
        word(r.operator) ||
        String(i + 1);
      fields.push(measure(name, r, dict(values[name])));
    }
  } else if (typeof data.rows === 'number') {
    if (data.measurements) {
      for (const [k, v] of Object.entries(dict(data.measurements))) {
        if (k === 'preview_s' && v === dict(data.measurements).duration_s)
          continue;
        if (k === 'preview_points' && v === data.rows) continue;
        facts.push([caption(k), format(v)]);
      }
    } else facts.push(['Rows', format(data.rows)]);
    if (data.kind === 'vision') {
      const im = dict(data.images),
        masks = dict(data.masks),
        language = dict(data.language);
      facts.push(
        ['Readable', format(im.readable)],
        ['Flagged', format(dict(data.quality).flagged)],
      );
      if (masks.aligned != null)
        facts.push(['Aligned masks', format(masks.aligned)]);
      if (language.complete != null)
        facts.push(['Complete pairs', format(language.complete)]);
      for (const [k, v] of Object.entries({ ...im, ...language })) {
        const field = dict(v);
        if (field.count) fields.push(measure(caption(k), field, {}));
      }
      for (const item of list(masks.classes)) {
        const c = dict(item);
        fields.push(measure(word(c.name), { ...c, type: 'Mask class' }, {}));
      }
    } else {
      for (const [name, value] of Object.entries(dict(data.columns))) {
        const c = dict(value);
        fields.push(measure(name, c, dict(c.distribution)));
      }
      if (!data.measurements) facts.push(['Columns', format(fields.length)]);
      if (data.target) {
        facts.push(
          ['Target', word(data.target)],
          ['Missing labels', format(dict(data.labels).missing)],
        );
        for (const entry of [data.labels, ...list(data.splits)]) {
          const group = dict(entry);
          for (const record of list(group.counts)) {
            const r = dict(record);
            if (
              typeof r.count !== 'number' ||
              typeof group.labeled !== 'number'
            )
              continue;
            labels.push({
              split:
                entry === data.labels
                  ? 'All rows'
                  : word(group.name) || 'Missing',
              label: word(r.value),
              count: r.count,
              total: group.labeled,
              missing: typeof group.missing === 'number' ? group.missing : 0,
            });
          }
        }
      }
    }
  } else return null;
  if (!fields.length) return null;
  return {
    media: data.media ? data : undefined,
    kind: model ? 'models' : 'datasets',
    title: word(data.title) || (data.measurements ? 'Measurements' : 'Columns'),
    facts,
    fields,
    labels,
  };
}

export function difference(field: Measure, previous?: Measure) {
  if (!previous) return 'Added';
  if (field.type !== previous.type || field.shape !== previous.shape)
    return 'Incompatible';
  const keys = [
    'mean',
    'missing',
    'l2',
    'elements',
    'count',
    'contribution',
    'drop',
    'pixels',
    'finite',
  ];
  for (const key of keys) {
    const a = field.stats[key],
      b = previous.stats[key];
    if (typeof a === 'number' && typeof b === 'number' && a !== b)
      return caption(key) + ' ' + (a > b ? '+' : '') + format(a - b);
  }
  return JSON.stringify(field.stats) === JSON.stringify(previous.stats)
    ? 'Same statistics'
    : 'Changed';
}
