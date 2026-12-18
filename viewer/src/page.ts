import { useEffect, useLayoutEffect, useRef, useState } from 'react';

import { str, type Page, type ViewerProps, type Query } from './core';

type Result = {
  request: string;
  window?: Page;
  error?: string;
  recovered?: string;
};

export const PAGE_SIZE = 64;

export function usePage(
  { report, page }: Pick<ViewerProps, 'report' | 'page'>,
  query: Query,
  selected?: string,
) {
  const [result, setResult] = useState<Result>();
  // Keep selection current without fetching a new window for every click.
  const selection = useRef(selected);
  useLayoutEffect(() => {
    selection.current = selected;
  }, [selected]);
  const index = report.sidecars.find(
    (item) => item.kind === 'index' || item.kind === 'records',
  );
  const revision = /^[a-f0-9]{32}\//.test(str(index?.path))
    ? str(index?.path).slice(0, 32)
    : undefined;
  const expired = !!(
    query.cursor &&
    query.revision &&
    revision &&
    query.revision !== revision
  );
  const request = JSON.stringify({
    ...query,
    revision,
    limit: PAGE_SIZE,
    cursor: expired ? undefined : query.cursor,
  });
  useEffect(() => {
    if (!page) return;
    const message = 'The index changed. Reopened at the first page.';
    const controller = new AbortController();
    const { signal } = controller;
    async function read() {
      const args: Query = {
        ...JSON.parse(request),
        selected: selection.current,
      };
      try {
        const window = await page!(args, signal);
        if (!signal.aborted)
          setResult({
            request,
            window,
            recovered: expired ? message : undefined,
          });
      } catch (error) {
        if (signal.aborted) return;
        // A cursor is scoped to the index and filters that produced it.
        if (
          !args.cursor ||
          !/cursor|inspection changed|revision/i.test(String(error))
        )
          throw error;
        const window = await page!(
          { ...args, cursor: undefined, revision: undefined },
          signal,
        );
        if (!signal.aborted)
          setResult({
            request,
            window,
            recovered: message,
          });
      }
    }
    const timer = setTimeout(
      () =>
        void read().catch((error) => {
          if (!signal.aborted) setResult({ request, error: String(error) });
        }),
      120,
    );
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [request, page, expired]);
  const current = page && result?.request === request ? result : undefined;
  return {
    request,
    window: current?.window,
    busy: !!page && !current,
    error: current?.error,
    recovered: current?.recovered,
  };
}
