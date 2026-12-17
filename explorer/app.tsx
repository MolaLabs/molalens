import { useEffect, useRef, useState, useMemo } from 'react';
import { createRoot } from 'react-dom/client';
import {
  ArrowDownTrayIcon,
  ArrowUpTrayIcon,
  ChevronRightIcon,
  ChevronDoubleLeftIcon,
  Bars3Icon,
  CubeIcon,
  TableCellsIcon,
  MusicalNoteIcon,
  FilmIcon,
  PhotoIcon,
  Square3Stack3DIcon,
  FolderIcon,
  LinkIcon,
  CheckIcon,
  CircleStackIcon,
  ChartBarIcon,
  ArrowsRightLeftIcon,
} from '@heroicons/react/24/outline';
import { readProfile, list, type RecordValue } from './board/profile';
import { ProfilePanel } from './board/ProfilePanel';
import { Search, Examples, Vision } from './board/ReportExamples';
import { Import } from './Import';
import { fileUrl, read, type Entry, type Navigate } from './api';
import './style.css';

const icon = (e: Entry) =>
  ({
    Audio: MusicalNoteIcon,
    Video: FilmIcon,
    'Point cloud': Square3Stack3DIcon,
    'Vision + language': PhotoIcon,
    'Grad-CAM': PhotoIcon,
    Tabular: TableCellsIcon,
    'Logistic regression': ChartBarIcon,
  })[e.info ?? ''] ?? (e.kind === 'models' ? CubeIcon : CircleStackIcon);
const same = (a: Entry, b: Entry) => a.name === b.name && a.kind === b.kind;
const reports = new Map<string, RecordValue>();
function useReport(id: string) {
  const [state, update] = useState<{ id: string; error?: string }>({ id: '' });
  useEffect(() => {
    if (!id || reports.has(id)) return;
    const ctrl = new AbortController();
    read<RecordValue>(fileUrl(id), ctrl.signal)
      .then((d) => {
        if (ctrl.signal.aborted) return;
        reports.set(id, d);
        if (reports.size > 10) reports.delete(reports.keys().next().value!);
        update({ id });
      })
      .catch((e) => {
        if (!ctrl.signal.aborted) update({ id, error: e.message });
      });
    return () => ctrl.abort();
  }, [id]);
  return {
    data: reports.get(id),
    error: id === state.id ? state.error : undefined,
  };
}
function Sidebar({
  items,
  entry,
  open,
  collapse,
}: {
  items: Entry[];
  entry: Entry;
  open: (id: string) => void;
  collapse: () => void;
}) {
  const [q, set] = useState('');
  const box = useRef<HTMLElement>(null);
  useEffect(() => {
    function key(e: KeyboardEvent) {
      if ((e.metaKey || e.ctrlKey) && e.key === 'k') {
        e.preventDefault();
        box.current?.querySelector('input')?.focus();
      }
    }
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  }, []);
  const [closed, toggle] = useState<string[]>([]);
  const seen = new Set<string>();
  const found = items.filter((x) => {
    const key = x.kind + '/' + x.name;
    if (seen.has(key)) return false;
    seen.add(key);
    return [x.name, x.info, x.source]
      .join(' ')
      .toLowerCase()
      .includes(q.toLowerCase());
  });
  return (
    <nav ref={box}>
      <div className="brand">
        <svg
          width="26"
          height="24"
          viewBox="0 0 28 24"
          fill="none"
          aria-hidden="true"
        >
          <path
            d="M3 19V5L14 17L25 5V19"
            stroke="#719fff"
            strokeWidth="4.3"
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        </svg>
        MolaLens
        <button
          className="icon"
          aria-label="Collapse sidebar"
          onClick={collapse}
        >
          <ChevronDoubleLeftIcon />
        </button>
      </div>
      <Search placeholder="Search library" value={q} change={set} />
      {['models', 'datasets'].map((kind) => {
        const group = found.filter((e) => e.kind === kind);
        if (!group.length) return null;
        const collapsed = !q && closed.includes(kind);
        return (
          <div key={kind} className="group">
            <button
              className="group-name"
              aria-expanded={!collapsed}
              onClick={() =>
                toggle(
                  collapsed
                    ? closed.filter((v) => v !== kind)
                    : [...closed, kind],
                )
              }
            >
              {kind}
              <span>{group.length}</span>
              <ChevronRightIcon />
            </button>
            {!collapsed &&
              group.map((x) => {
                const Icon = icon(x);
                return (
                  <button
                    key={x.id}
                    title={x.info || x.name}
                    className="entry"
                    aria-current={same(entry, x) ? 'page' : undefined}
                    onClick={() => open(x.id)}
                  >
                    <Icon />
                    <span>{x.name}</span>
                  </button>
                );
              })}
          </div>
        );
      })}
      {!found.length && <p>No matching entries</p>}
      <footer>
        <span />
        Local workspace
      </footer>
    </nav>
  );
}
function Downloads({ entry }: { entry: Entry }) {
  const ref = useRef<HTMLDetailsElement>(null);
  useEffect(() => {
    const close = (e: Event) => {
      if (ref.current && !ref.current.contains(e.target as Node))
        ref.current.open = false;
    };
    document.addEventListener('pointerdown', close);
    return () => document.removeEventListener('pointerdown', close);
  }, []);
  return (
    <details
      ref={ref}
      onKeyDown={(e) => {
        if (e.key === 'Escape') ref.current!.open = false;
      }}
    >
      <summary className="btn">
        <ArrowDownTrayIcon />
        Export
      </summary>
      <div className="menu">
        {entry.files.map((file) => (
          <a
            key={file}
            download
            href={fileUrl(entry.id, file) + '?download'}
            onClick={() => {
              ref.current!.open = false;
            }}
          >
            {
              {
                'mola.json': 'Report · JSON',
                'heads.npz': 'All attention heads · NPZ',
                'view.html': 'Interactive view · HTML',
              }[file]
            }
          </a>
        ))}
      </div>
    </details>
  );
}

function ModelFrame({
  entry,
  params,
  go,
}: {
  entry: Entry;
  params: URLSearchParams;
  go: Navigate;
}) {
  const ref = useRef<HTMLIFrameElement>(null);
  const cleanup = useRef(() => {});
  const index = Number(params.get('panel') || 0);
  useEffect(() => {
    const input =
      ref.current?.contentDocument?.querySelectorAll<HTMLInputElement>(
        '.tabs input',
      )[index];
    if (input && !input.checked) input.click();
  }, [index]);
  const [address] = useState(() => {
    const hash = params.get('focus') || '';
    const focus =
      entry.id === 'qwen' && index === 0 && !hash.startsWith('layer=')
        ? params.get('attention') || 'layer=20&head=13&query=11'
        : hash;
    return fileUrl(entry.id, 'view.html') + '#' + focus;
  });
  useEffect(() => () => cleanup.current(), []);
  function mount() {
    cleanup.current();
    const w = ref.current?.contentWindow;
    if (!w) return;
    const doc = w.document;
    const style = doc.createElement('style');
    style.textContent =
      '.mola-report.mm{padding:0 1px 18px;max-width:none}.mola-report.mm .m-title,.mola-report.mm .tabs{display:none!important}.mm .page{margin-top:0!important}.mm .m-facts{margin:0 0 8px}.mm .tabs{margin-top:0}.mm .hierarchy,.mm .outline{--height:clamp(380px,calc(100vh - 174px),1000px)}.mm .tabs label:first-child{padding-left:6px}';
    doc.head.appendChild(style);
    const radios = Array.from(
      doc.querySelectorAll<HTMLInputElement>('.tabs input'),
    );
    if (radios[index]) radios[index].checked = true;
    const sync = () => {
      const i = radios.findIndex((r) => r.checked);
      const focus = w.location.hash.slice(1);
      go(
        {
          focus,
          ...(focus.startsWith('layer=') ? { attention: focus } : {}),
          panel: i > 0 ? String(i) : '',
        },
        true,
      );
    };
    doc.addEventListener('change', sync);
    doc.addEventListener('click', sync);
    w.addEventListener('popstate', sync);
    cleanup.current = () => {
      doc.removeEventListener('change', sync);
      doc.removeEventListener('click', sync);
      w.removeEventListener('popstate', sync);
    };
  }
  return (
    <iframe
      ref={ref}
      src={address}
      onLoad={mount}
      title={entry.name + ' inspector'}
    />
  );
}

function Detail({
  entry,
  versions,
  params,
  go,
  open,
}: {
  entry: Entry;
  versions: Entry[];
  params: URLSearchParams;
  go: Navigate;
  open: (id: string) => void;
}) {
  const [copied, copy] = useState('');
  const showCompare = params.has('compare');
  const { data, error } = useReport(entry.id);
  const comparison = versions.find(
    (e) => e.id === params.get('compare') && e.id !== entry.id,
  );
  const before = useReport(comparison?.id || '');
  const profile = useMemo(() => readProfile(data), [data]);
  const previous = useMemo(() => readProfile(before.data), [before.data]);
  const model = entry.kind === 'models',
    visual = entry.files.includes('view.html'),
    vision = data?.kind === 'vision';
  const panels = entry.panels?.length ? entry.panels : ['Inspect'];
  const choices = [
    ...(visual
      ? panels.flatMap((title, i) =>
          title === 'Weights' &&
          profile?.title === 'Weights' &&
          panels.length > 1
            ? []
            : [['view', title, String(i)]],
        )
      : []),
    ...(!visual || profile?.title === 'Weights' || panels.length === 1
      ? [
          [
            'profile',
            model && profile?.title === 'Weights' && panels.length > 1
              ? 'Weights'
              : 'Profile',
            '',
          ],
        ]
      : []),
    ...(list(data?.examples).length ? [['examples', 'Examples', '']] : []),
    ['files', 'Files', ''],
  ];
  const tab =
    choices.find((t) => t[0] === params.get('tab'))?.[0] ?? choices[0][0];
  function change(key: string, panel: string) {
    go({ tab: key, ...(panel ? { panel: panel === '0' ? '' : panel } : {}) });
  }
  const here = params.get('field') || '';
  const Icon = icon(entry);
  const related = (
    {
      chair: 'points',
      meteor: 'video',
      notes: 'audio',
      points: 'chair',
      video: 'meteor',
      audio: 'notes',
    } as Record<string, string>
  )[entry.id];
  return (
    <>
      <div className="heading">
        <div className="title">
          <Icon />
          <h1>{entry.name}</h1>
          {versions.length > 1 ? (
            <select
              aria-label="Version"
              value={entry.id}
              onChange={(e) => open(e.target.value)}
            >
              {versions.map((v) => (
                <option key={v.id} value={v.id}>
                  @{v.version}
                </option>
              ))}
            </select>
          ) : (
            <span className="version">@{entry.version}</span>
          )}
          <small>{entry.info}</small>
        </div>
        <div className="actions">
          {entry.demo && related && (
            <button className="btn" onClick={() => open(related)}>
              {model ? 'View input' : 'View model'}
            </button>
          )}
          {versions.length > 1 && tab === 'profile' && (
            <button
              className="btn"
              aria-pressed={showCompare}
              onClick={() => {
                go({
                  compare: showCompare
                    ? ''
                    : versions.find((v) => entry.id !== v.id)!.id,
                });
              }}
            >
              <ArrowsRightLeftIcon />
              Compare
            </button>
          )}
          <button
            className="icon"
            aria-label="Copy local link"
            title="Copy local link"
            onClick={async () => {
              try {
                await navigator.clipboard.writeText(location.href);
                copy('Copied');
              } catch {
                copy('Select the address in the browser');
              }
              setTimeout(() => copy(''), 2400);
            }}
          >
            {copied ? <CheckIcon /> : <LinkIcon />}
          </button>
          {copied && <small>{copied}</small>}
          <Downloads entry={entry} />
        </div>
      </div>
      <div className="tabs">
        {choices.map(([key, title, panel]) => (
          <button
            key={key + panel}
            aria-pressed={
              key === tab && (!panel || panel === (params.get('panel') || '0'))
            }
            onClick={() => change(key, panel)}
          >
            {title}
          </button>
        ))}
        <small>{entry.demo ? entry.source : 'Local import'}</small>
      </div>
      <div key={tab} className={'body ' + tab}>
        {tab === 'view' ? (
          <ModelFrame entry={entry} params={params} go={go} />
        ) : tab === 'files' ? (
          <div className="files">
            <strong>Report files</strong>
            {entry.files.map((file) => (
              <a href={fileUrl(entry.id, file) + '?download'} key={file}>
                <FolderIcon />
                {file}
                <ArrowDownTrayIcon />
              </a>
            ))}
            <p>Source · {entry.source}</p>
            {entry.sha256 && <p>SHA-256 · {entry.sha256}</p>}
            <p>
              Report JSON can contain labels, frequent values and retained
              examples. Review it before sharing.
            </p>
          </div>
        ) : error ? (
          <p role="alert">{error}</p>
        ) : !data ? (
          <div className="waiting" aria-label="Opening report" />
        ) : !profile ? (
          <p role="alert">This report has no supported measurements.</p>
        ) : tab === 'examples' ? (
          vision ? (
            <Vision {...{ data, params, go }} />
          ) : (
            <Examples local {...{ data, params, go }} />
          )
        ) : (
          <>
            {comparison && (
              <div className="tools compare">
                Compare @{entry.version} with{' '}
                <select
                  aria-label="Compare with"
                  value={comparison?.id || ''}
                  onChange={(e) => go({ compare: e.target.value })}
                >
                  {versions
                    .filter((v) => entry.id !== v.id)
                    .map((v) => (
                      <option key={v.id} value={v.id}>
                        @{v.version}
                      </option>
                    ))}
                </select>
                {before.error ||
                  (!previous
                    ? 'Opening report…'
                    : 'Select a row to compare each statistic.')}
              </div>
            )}
            <ProfilePanel
              profile={profile}
              previous={previous ?? undefined}
              selected={here}
              select={(key) => go({ field: key }, true)}
              openExamples={
                list(data.examples).length
                  ? (label, split) =>
                      go({
                        tab: 'examples',
                        label,
                        split: split === 'All rows' ? '' : split,
                        q: '',
                        row: '',
                        status: '',
                      })
                  : undefined
              }
            />
          </>
        )}
      </div>
    </>
  );
}

function Workspace() {
  const [items, set] = useState<Entry[]>([]),
    [error, fail] = useState(''),
    [loading, load] = useState(true);
  const [params, route] = useState(new URLSearchParams(location.search));
  const [modal, show] = useState<{ file?: File }>();
  const [hidden, hide] = useState(matchMedia('(max-width:820px)').matches);
  useEffect(() => {
    const close = (e: KeyboardEvent) => {
      if (
        e.key === 'Escape' &&
        matchMedia('(max-width:820px)').matches &&
        !modal
      )
        hide(true);
    };
    window.addEventListener('keydown', close);
    return () => window.removeEventListener('keydown', close);
  }, [modal]);
  const entry =
    items.find((r) => r.id === params.get('id')) ||
    items.find((r) => r.id === 'qwen') ||
    items[0];
  function navigate(p: URLSearchParams, replace = false) {
    const url = '?' + p;
    if (location.search !== url)
      history[replace ? 'replaceState' : 'pushState'](null, '', url);
    route(p);
  }
  const go: Navigate = (patch, replace = false) => {
    const p = new URLSearchParams(location.search);
    for (const [k, v] of Object.entries(patch))
      if (v) p.set(k, v);
      else p.delete(k);
    if (p.toString() !== location.search.slice(1)) navigate(p, replace);
  };
  function open(id: string) {
    if (matchMedia('(max-width:820px)').matches) hide(true);
    navigate(new URLSearchParams({ id }));
  }
  async function refresh(id?: string) {
    try {
      set(await read<Entry[]>('/api/catalog'));
      if (id) open(id);
    } catch (e) {
      fail((e as Error).message);
    } finally {
      load(false);
    }
  }
  useEffect(() => {
    refresh();
    const pop = () => route(new URLSearchParams(location.search));
    window.addEventListener('popstate', pop);
    return () => window.removeEventListener('popstate', pop);
  }, []);
  useEffect(() => {
    document.title = (entry?.name || 'Local workspace') + ' · Mola';
  }, [entry]);
  const versions = entry
    ? items.filter((v) => same(v, entry)).sort((a, b) => b.version - a.version)
    : [];
  return (
    <div
      className={'shell' + (hidden ? ' collapsed' : '')}
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        if (!modal && e.dataTransfer.files[0])
          show({ file: e.dataTransfer.files[0] });
      }}
    >
      {!hidden && entry && (
        <button
          className="shade"
          aria-label="Close navigation"
          onClick={() => hide(true)}
        />
      )}
      {!hidden && entry && (
        <Sidebar
          items={items}
          entry={entry}
          open={open}
          collapse={() => hide(true)}
        />
      )}
      <main>
        <header>
          {hidden && entry && (
            <button
              className="icon"
              aria-label="Open sidebar"
              onClick={() => hide(false)}
            >
              <Bars3Icon />
            </button>
          )}
          <span>Local workspace</span>
          <ChevronRightIcon />
          <span className="crumb">{entry?.kind || 'Library'}</span>
          <button className="primary" onClick={() => show({})}>
            <ArrowUpTrayIcon />
            Import
          </button>
        </header>
        {error ? (
          <p role="alert">{error}</p>
        ) : loading ? null : entry ? (
          <Detail key={entry.id} {...{ entry, versions, params, go, open }} />
        ) : (
          <div className="blank">
            <strong>Open a model or dataset</strong>
            <p>Drop a file here or choose Import.</p>
          </div>
        )}
      </main>
      {modal && (
        <Import
          initial={modal.file}
          close={() => show(undefined)}
          complete={(id) => {
            show(undefined);
            refresh(id);
          }}
        />
      )}
    </div>
  );
}
createRoot(document.getElementById('root')!).render(<Workspace />);
