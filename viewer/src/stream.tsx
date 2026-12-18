import { useEffect, useRef, useState } from 'react';
import { csvChunk, fmt, type Query, type ViewerProps } from './core';

type Options = {
  page: NonNullable<ViewerProps['page']>;
  query: Query;
  revision: string;
  count: number;
  pathsOnly?: boolean;
};

type SavePicker = (options: {
  suggestedName: string;
}) => Promise<FileSystemFileHandle>;

// Keep one schema across pages. Values and turns can have different keys per row.
const fields = [
  'path',
  'locator',
  'id',
  'hash',
  'split',
  'labels',
  'issues',
  'values',
  'text',
  'turns',
];

export async function writeMatches(
  { page, query, revision, count, pathsOnly }: Options,
  file: WritableStream<string>,
  signal: AbortSignal,
  progress: (rows: number) => void,
) {
  const writer = file.getWriter();
  const columns = pathsOnly ? ['path', 'locator', 'split', 'hash'] : fields;
  try {
    let written = 0;
    let cursor: string | undefined;
    do {
      signal.throwIfAborted();
      const result = await page(
        { ...query, revision, selected: undefined, cursor, limit: 64 },
        signal,
      );
      signal.throwIfAborted();
      if (
        result.revision !== revision ||
        result.count !== count ||
        !result.items.length ||
        written + result.items.length > count ||
        (result.next && result.next === cursor)
      )
        throw Error(
          'The saved index changed or returned an incomplete page. Refresh and retry.',
        );
      await writer.write(csvChunk(result.items, columns, written === 0));
      written += result.items.length;
      progress(written);
      cursor = result.next;
    } while (cursor);
    signal.throwIfAborted();
    if (written !== count)
      throw Error('The index returned fewer rows than expected.');
    await writer.close();
  } catch (error) {
    await writer.abort().catch(() => undefined);
    throw error;
  } finally {
    writer.releaseLock();
  }
}

export function StreamMatches(props: Options) {
  const request = useRef<AbortController | null>(null);
  const [progress, setProgress] = useState<number>();
  const [message, setMessage] = useState('');
  useEffect(() => () => request.current?.abort(), []);
  const picker = (window as Window & { showSaveFilePicker?: SavePicker })
    .showSaveFilePicker;
  async function start() {
    if (!picker || request.current) return;
    const controller = new AbortController();
    request.current = controller;
    setProgress(0);
    setMessage('');
    try {
      const handle = await picker.call(window, {
        suggestedName: props.pathsOnly ? 'leakage.csv' : 'matches.csv',
      });
      controller.signal.throwIfAborted();
      await writeMatches(
        props,
        await handle.createWritable(),
        controller.signal,
        setProgress,
      );
      setMessage(fmt(props.count) + ' records saved');
    } catch (error) {
      if (!(error instanceof DOMException && error.name === 'AbortError'))
        setMessage(String(error));
    } finally {
      request.current = null;
      setProgress(undefined);
    }
  }
  return (
    <>
      {progress !== undefined ? (
        <button onClick={() => request.current?.abort()}>
          Cancel CSV · {fmt(progress)} of {fmt(props.count)}
        </button>
      ) : (
        <button
          disabled={!picker}
          title={
            picker
              ? 'Stream matching indexed records to disk'
              : 'This browser cannot stream to a local file. Download the current page instead.'
          }
          onClick={start}
        >
          {props.pathsOnly
            ? 'Export affected paths ↓'
            : 'All matching rows CSV ↓'}
        </button>
      )}
      {message && <span role="status">{message}</span>}
    </>
  );
}
