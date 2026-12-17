import { useState } from 'react';
import { fmt, save, size, str, title, type ViewerState } from './core';
import { validateReport, type Report } from './schema';

declare const __LENS_TEMPLATE__: string | undefined;
const marker = ['<!--', 'LENS_DATA', '-->'].join('');
function template() {
  if (__LENS_TEMPLATE__) return __LENS_TEMPLATE__;
  const html = document.documentElement.cloneNode(true) as HTMLElement;
  html.querySelector('#root')!.replaceChildren();
  html.querySelector('#lens-data')!.textContent = marker;
  return '<!doctype html>' + html.outerHTML;
}
function portable(key: string, value: unknown) {
  if (
    /(?:password|private_key|secret(?:_access_key)?|credentials?|token|api_key|authorization|cookie|signed_url|access_key(?:_id)?|session_id)$/i.test(
      key,
    )
  )
    return undefined;
  if (
    typeof value === 'string' &&
    (/(?:https?|s3|file):\/\//i.test(value) ||
      /(^|\s)(?:\/[\w.-]+\/|[a-z]:[\\/]|~\/|\\\\)/i.test(value) ||
      /\b(?:Bearer\s+|(?:hf_|ghp_|github_pat_|sk-)[a-zA-Z0-9_-]{12,}|AKIA[A-Z0-9]{16})/.test(
        value,
      ))
  )
    return '[redacted]';
  return value;
}
export function exportReport(report: Report, state: ViewerState = {}): string {
  const input = validateReport(report);
  const data = JSON.stringify(
    {
      reports: [{ ...input, sidecars: [] }],
      state: {
        ...state,
        active: 0,
        columns: {
          ...state.columns,
          search: undefined,
          cursor: undefined,
          revision: undefined,
        },
        classes: {
          ...state.classes,
          search: undefined,
          cursor: undefined,
          revision: undefined,
        },
        layers: {
          ...state.layers,
          search: undefined,
          cursor: undefined,
          revision: undefined,
        },
        rowFields: { ...state.rowFields, search: undefined },
        leakage: state.leakage && {
          ...state.leakage,
          query: {
            ...state.leakage.query,
            cursor: undefined,
            revision: undefined,
            q: undefined,
          },
        },
        query: {
          ...state.query,
          cursor: undefined,
          revision: undefined,
          q: undefined,
        },
      },
    },
    portable,
  )
    .replaceAll('<', '\\u003c')
    .replaceAll('>', '\\u003e')
    .replaceAll('&', '\\u0026');
  return template().replace(marker, () => data);
}
export function ExportDialog({
  report,
  state,
  close,
}: {
  report: Report;
  state: ViewerState;
  close: () => void;
}) {
  const [included, set] = useState(() => report.previews.map((_, i) => i));
  const rows = report.previews.filter((_, i) => included.includes(i));
  const file = new Blob([exportReport({ ...report, previews: rows }, state)], {
    type: 'text/html;charset=utf-8',
  });
  return (
    <div className="lv-dimmer" onKeyDown={(e) => e.key === 'Escape' && close()}>
      <section
        role="dialog"
        aria-modal
        aria-label="Export report"
        className="lv-card lv-modal"
      >
        <div className="lv-tools">
          <h2>Export report</h2>
          <button onClick={close}>×</button>
        </div>
        <code>{title(report)}</code>
        <p>
          Standalone HTML · {size(file.size)} · {rows.length} of{' '}
          {report.previews.length} examples
        </p>
        {!!report.previews.length && (
          <>
            <label>
              <input
                type="checkbox"
                checked={included.length === report.previews.length}
                onChange={(e) =>
                  set(e.target.checked ? report.previews.map((_, i) => i) : [])
                }
              />{' '}
              Include all embedded examples
            </label>
            <div className="lv-review">
              {report.previews.map((row, i) => (
                <label key={i}>
                  <input
                    type="checkbox"
                    checked={included.includes(i)}
                    onChange={(e) =>
                      set(
                        e.target.checked
                          ? [...included, i]
                          : included.filter((j) => j !== i),
                      )
                    }
                  />
                  <code>
                    {str(row.path)} · {fmt(row.locator ?? row.id)}
                  </code>
                </label>
              ))}
            </div>
          </>
        )}
        <p>
          Check that selected rows, labels and thumbnails are safe to share.
        </p>
        <div className="lv-tools">
          <span />
          <button onClick={close}>Cancel</button>
          <button
            className="lv-primary"
            onClick={() => {
              save(file, 'lens-report.html');
              close();
            }}
          >
            Download HTML
          </button>
        </div>
      </section>
    </div>
  );
}
