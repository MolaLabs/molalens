import { describe, expect, it } from 'vitest';
import { difference, readProfile } from './board/profile';

describe('portable profiles', () => {
  it('keeps split counts and the labeled denominator', () => {
    const counts = {
      labeled: 2,
      missing: 1,
      counts: [{ value: false, count: 2 }],
    };
    const data = readProfile({
      schema: 1,
      rows: 3,
      target: 'fraud',
      labels: counts,
      splits: [{ name: 'test', ...counts }],
      columns: { fraud: { type: 'bool', top: counts.counts } },
    });
    expect(data?.labels[1]).toEqual({
      split: 'test',
      label: 'false',
      count: 2,
      total: 2,
      missing: 1,
    });
    expect(data?.fields[0].bins).toEqual([2]);
  });
  it('only compares matching shapes and types', () => {
    const data = readProfile({
      schema: 1,
      title: 'Weights',
      rows: [{ tensor: 'head', shape: [2, 1], mean: 2, dtype: 'float32' }],
      values: { head: { edges: [1, 3], counts: [2] } },
    })!;
    const field = data.fields[0];
    expect(field.bins).toEqual([2]);
    expect(difference(field, { ...field, shape: '2' })).toBe('Incompatible');
    expect(difference(field, { ...field, stats: { mean: 1 } })).toBe('Mean +1');
  });
  it('leaves incompatible reports out', () => {
    expect(readProfile(null)).toBeNull();
    expect(readProfile({ schema: 2, rows: [{}] })).toBeNull();
    expect(readProfile({ schema: 1, columns: {} })).toBeNull();
  });
});
