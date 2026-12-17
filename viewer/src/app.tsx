import { useCallback, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  Comparison,
  ExportDialog,
  LensViewer,
  Search,
  fmt,
  scope,
  size,
  str,
  title,
  validateReport,
  type Data,
  type Page,
  type Query,
  type Report,
  type ViewerState,
} from './index';

type Start = {
  reports: Report[];
  local?: boolean;
  workspace?: string;
  state?: ViewerState;
};
type Entry = {
  path: string;
  name: string;
  directory: boolean;
  size?: number;
  format?: string;
};
type Listing = { entries: Entry[]; recent?: string[]; more?: boolean };

const endpoint = (name: string) =>
  location.pathname.replace(/\/?$/, '/') + name;
async function api<T>(
  name: string,
  body?: Data,
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch(endpoint(name), {
    signal,
    ...(body
      ? {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        }
      : {}),
  });
  const result = await response.json();
  if (!response.ok)
    throw Error(str(result.error) || str(result.detail) || response.statusText);
  return result;
}
function App({ start }: { start: Start }) {
  const local =
    start.local === true &&
    location.hostname === '127.0.0.1' &&
    location.protocol === 'http:';
  const [reports, setReports] = useState(start.reports.map(validateReport));
  const [workspace, setWorkspace] = useState(start.workspace || 'Workspace'),
    [notice, tell] = useState('');
  const [states, setStates] = useState<Record<number, ViewerState>>(() => {
    // Reopening a workspace creates a new revision. Cursors belong to the old one.
    const state = start.state ?? {};
    const leakage = state.leakage;
    return {
      [state.active ?? 0]: {
        ...state,
        query: { ...state.query, cursor: undefined, revision: undefined },
        columns: { ...state.columns, cursor: undefined, revision: undefined },
        classes: { ...state.classes, cursor: undefined, revision: undefined },
        layers: { ...state.layers, cursor: undefined, revision: undefined },
        leakage: leakage && {
          ...leakage,
          query: { ...leakage.query, cursor: undefined, revision: undefined },
        },
      },
    };
  });
  const [active, pick] = useState(
    Math.max(0, Math.min(start.state?.active ?? 0, reports.length - 1)),
  );
  const [open, browse] = useState(false),
    [folder, setFolder] = useState(''),
    [listing, setListing] = useState<Listing>({ entries: [] }),
    [folderPage, setFolderPage] = useState(0),
    [q, setQ] = useState('');
  const [selected, select] = useState<Entry>(),
    [pending, wait] = useState(false),
    [review, exporting] = useState(false);
  const [other, choose] = useState(active === 0 ? 1 : 0),
    [result, compare] = useState<Data>();
  const report = reports[active],
    state = { ...states[active], active };
  const page = useCallback(
    (query: Query, signal: AbortSignal) =>
      api<Page>('page', { active, collection: 'examples', ...query }, signal),
    [active],
  );
  const thumbnail = useCallback(
    (path: string) =>
      endpoint(
        'image?active=' +
          active +
          '&size=thumb&path=' +
          encodeURIComponent(path),
      ),
    [active],
  );
  useEffect(() => {
    if (!local || (!open && reports.length)) return;
    const cancel = new AbortController();
    setListing({ entries: [] });
    select(undefined);
    api<Listing>(
      'browse?' +
        new URLSearchParams({ path: folder, q, page: String(folderPage) }),
      undefined,
      cancel.signal,
    )
      .then(setListing)
      .catch((e) => {
        if (!cancel.signal.aborted) tell(String(e));
      });
    return () => cancel.abort();
  }, [open, folder, local, reports.length, folderPage, q]);
  function goToFolder(path: string) {
    setQ('');
    setFolderPage(0);
    setFolder(path);
  }
  async function run(task: () => Promise<void>) {
    wait(true);
    tell('');
    try {
      await task();
    } catch (e) {
      tell(String(e));
    } finally {
      wait(false);
    }
  }
  function activate(i: number) {
    pick(i);
    if (other === i) choose(i === 0 ? 1 : 0);
    compare(undefined);
    tell('');
  }
  function load(path: string) {
    return run(async () => {
      const data = await api<Start>('open', { path });
      setReports(data.reports.map(validateReport));
      activate(data.reports.length - 1);
      setQ('');
      setFolderPage(0);
      browse(false);
    });
  }
  const compareMode = reports[other]?.kind === report?.kind ? 'diff' : 'check';
  const entries = listing.entries;
  return (
    <div
      className="lens-viewer lv-app"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        if (!local) return;
        browse(true);
        tell(
          'Choose the dropped file in its local folder. Browser paths are hidden.',
        );
      }}
    >
      <header className="lv-tools">
        <strong>MolaLens</strong>
        {local ? (
          <>
            <span>{workspace}</span>
            <small>{location.host} · Authenticated</small>
            <button
              disabled={pending}
              onClick={() =>
                run(async () => {
                  const saved = await api<{ workspace: string }>('save', {
                    workspace,
                    state,
                  });
                  setWorkspace(saved.workspace);
                  tell('Workspace saved');
                })
              }
            >
              Save workspace
            </button>
            <button disabled={!report} onClick={() => exporting(true)}>
              Export report
            </button>
          </>
        ) : (
          <small>
            Offline report · v1 · {report?.previews.length ?? 0} embedded
            examples · Search covers this sample only
          </small>
        )}
      </header>
      <div className="lv-body">
        {(reports.length > 1 || (local && report)) && (
          <nav>
            <h2>Workspace</h2>
            {reports.map((r, i) => (
              <button
                key={i}
                title={title(r)}
                aria-pressed={i === active}
                onClick={() => activate(i)}
              >
                {title(r)}
              </button>
            ))}
            {local && (
              <>
                <button onClick={() => browse(true)}>
                  ＋ Open file or folder
                </button>
                {reports.length > 1 && (
                  <>
                    <h2>Compare with</h2>
                    <select
                      aria-label="Compare with"
                      value={other}
                      onChange={(e) => choose(+e.target.value)}
                    >
                      {reports.map(
                        (r, i) =>
                          i !== active && (
                            <option key={i} value={i}>
                              {title(r)}
                            </option>
                          ),
                      )}
                    </select>
                    <button
                      disabled={
                        pending ||
                        !reports[other] ||
                        (compareMode === 'diff' && report.kind === 'dataset')
                      }
                      onClick={() =>
                        run(async () => {
                          const swap =
                            compareMode === 'check' &&
                            report.kind === 'dataset';
                          compare(
                            await api<Data>('compare', {
                              action: compareMode,
                              left: swap ? other : active,
                              right: swap ? active : other,
                            }),
                          );
                        })
                      }
                    >
                      {compareMode === 'check'
                        ? 'Check compatibility'
                        : 'Diff checkpoints'}
                    </button>
                  </>
                )}
              </>
            )}
          </nav>
        )}
        <main>
          {notice && !open && <div className="lv-notice">{notice}</div>}
          {result ? (
            <>
              <button onClick={() => compare(undefined)}>‹ Back</button>
              <Comparison result={result} />
            </>
          ) : report ? (
            <>
              <LensViewer
                key={active}
                report={report}
                hideExport
                offline={!local}
                initialState={state}
                onConfirm={
                  local
                    ? (values) =>
                        run(async () => {
                          const updated = validateReport(
                            await api<Report>('confirm', { active, values }),
                          );
                          setReports((current) =>
                            current.map((item, i) =>
                              i === active ? updated : item,
                            ),
                          );
                          compare(undefined);
                          tell(
                            'Spec confirmed. Save the workspace to keep this change.',
                          );
                        })
                    : undefined
                }
                onStateChange={(s) => setStates({ ...states, [active]: s })}
                page={local && report.sidecars.length ? page : undefined}
                thumbnail={local ? thumbnail : undefined}
                fullImage={
                  local
                    ? (path) =>
                        endpoint(
                          'image?active=' +
                            active +
                            '&path=' +
                            encodeURIComponent(path),
                        )
                    : undefined
                }
              />
              {!local && (
                <p>
                  Inspection coverage · {scope(report) || fmt(report.coverage)}
                </p>
              )}
            </>
          ) : local ? (
            <div className="lv-empty">
              <div>
                <svg
                  width="40"
                  height="40"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="#8ebdff"
                >
                  <path d="M2 5h8l2 2h10v13H2Z" />
                </svg>
                <h1>Open a file or folder</h1>
                <p>
                  A dataset, a model, or a folder with both. Reads stay on this
                  computer.
                </p>
                <button className="lv-primary" onClick={() => browse(true)}>
                  Open file or folder
                </button>
                <p>
                  or drop it here · or run <code>lens view &lt;path&gt;</code>
                </p>
              </div>
              {!!listing.recent?.length && (
                <>
                  <h2>Recent</h2>
                  {listing.recent.map((p) => (
                    <button key={p} onClick={() => load(p)}>
                      {p}
                    </button>
                  ))}
                </>
              )}
            </div>
          ) : (
            <p>No reports embedded</p>
          )}
        </main>
      </div>
      {local && open && (
        <div
          className="lv-dimmer"
          onKeyDown={(e) => e.key === 'Escape' && browse(false)}
        >
          <section
            role="dialog"
            aria-modal
            aria-label="Open file or folder"
            className="lv-card lv-modal"
          >
            <div className="lv-tools">
              <h2>Open · {folder || '/'}</h2>
              <button onClick={() => browse(false)}>×</button>
            </div>
            {notice && <p>{notice}</p>}
            <Search
              value={q}
              change={(term) => {
                setFolderPage(0);
                setQ(term);
              }}
              placeholder="Filter this folder"
            />
            <div key={folder + folderPage + q} className="lv-review">
              {folder && (
                <button
                  onClick={() =>
                    goToFolder(folder.split('/').slice(0, -1).join('/'))
                  }
                >
                  ‹ Up
                </button>
              )}
              {entries.map((e) => (
                <div key={e.path} className="lv-tools">
                  <button
                    aria-pressed={e.path === selected?.path}
                    onClick={() => select(e)}
                    onDoubleClick={() =>
                      e.directory ? goToFolder(e.path) : load(e.path)
                    }
                  >
                    <code>{e.name}</code>
                    <small>{e.format}</small>
                    <small>{e.directory ? 'Folder' : size(e.size)}</small>
                  </button>
                  {e.directory && (
                    <button
                      aria-label={'Browse ' + e.name}
                      onClick={() => goToFolder(e.path)}
                    >
                      ›
                    </button>
                  )}
                </div>
              ))}
            </div>
            {(folderPage > 0 || listing.more) && (
              <div className="lv-tools">
                <button
                  disabled={!folderPage}
                  onClick={() => setFolderPage(folderPage - 1)}
                >
                  Previous
                </button>
                <span>Page {folderPage + 1}</span>
                <button
                  disabled={!listing.more}
                  onClick={() => setFolderPage(folderPage + 1)}
                >
                  Next
                </button>
              </div>
            )}
            <div className="lv-tools">
              <span />
              <button onClick={() => browse(false)}>Cancel</button>
              <button
                className="lv-primary"
                disabled={pending || !selected}
                onClick={() => selected && load(selected.path)}
              >
                {pending ? 'Opening…' : 'Open ' + (selected?.name ?? '')}
              </button>
            </div>
          </section>
        </div>
      )}
      {review && (
        <ExportDialog
          report={report}
          state={state}
          close={() => exporting(false)}
        />
      )}
    </div>
  );
}
const root = createRoot(document.getElementById('root')!);
try {
  const start = JSON.parse(document.getElementById('lens-data')!.textContent!);
  start.reports.forEach(validateReport);
  root.render(<App start={start} />);
} catch (e) {
  root.render(<p>{String(e)}</p>);
}
