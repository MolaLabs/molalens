import { useState, useRef, useEffect } from 'react';
import { ArrowUpTrayIcon, XMarkIcon } from '@heroicons/react/24/outline';
import { formats, send } from './api';

export function Import({
  initial,
  close,
  complete,
}: {
  initial?: File;
  close: () => void;
  complete: (id: string) => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const [file, set] = useState(initial);
  const [error, fail] = useState('');
  const [busy, working] = useState(false);
  const tabular = /\.(csv|tsv|parquet|arrow)$/i.test(file?.name ?? '');
  useEffect(() => {
    ref.current?.showModal();
  }, []);
  return (
    <dialog
      ref={ref}
      aria-label="Import file"
      onCancel={(e) => {
        e.preventDefault();
        if (!busy) close();
      }}
    >
      <form
        onSubmit={async (e) => {
          e.preventDefault();
          if (!file || busy) return;
          const data = new FormData(e.currentTarget);
          working(true);
          fail('');
          try {
            complete(await send(file, data));
          } catch (err) {
            fail((err as Error).message);
            working(false);
          }
        }}
      >
        <div className="line">
          <strong>Import file</strong>
          <button
            type="button"
            className="icon"
            aria-label="Close"
            disabled={busy}
            onClick={close}
          >
            <XMarkIcon />
          </button>
        </div>
        <fieldset disabled={busy}>
          <label
            className="upload"
            onDrop={(e) => {
              e.preventDefault();
              if (!busy && e.dataTransfer.files[0])
                set(e.dataTransfer.files[0]);
            }}
            onDragOver={(e) => e.preventDefault()}
          >
            <ArrowUpTrayIcon width={21} />
            <b>{file?.name || 'Drop a file or browse'}</b>
            <span>
              CSV, TSV, Parquet, Arrow, XYZ, WAV, MP4, PNG, JPEG, ONNX,
              SafeTensors, attention NPZ or Mola JSON
            </span>
            <input
              aria-label="Choose file"
              type="file"
              accept={formats}
              onChange={(e) => set(e.target.files?.[0])}
            />
          </label>
          {file && (
            <div key={file.name} className="fields">
              <label>
                Entry name
                <input
                  required
                  name="name"
                  maxLength={120}
                  defaultValue={file.name.replace(/\.[^.]+$/, '')}
                />
              </label>
              <small>
                Reuse a name to add a version. Identical imports open the
                existing version.
              </small>
              {tabular && (
                <div className="row">
                  {['Target', 'Positive label', 'Split'].map((title, i) => (
                    <label key={title}>
                      {title}
                      <input
                        name={['target', 'positive', 'split'][i]}
                        placeholder={['is_fraud', 'true', 'split'][i]}
                      />
                    </label>
                  ))}
                </div>
              )}
              {(tabular || /\.(jpe?g|png|wav|mp4|xyz)$/i.test(file.name)) && (
                <label className="check">
                  <input type="checkbox" name="sample" value="yes" />
                  Include{' '}
                  {tabular ? 'up to 200 example rows' : 'a media preview'} in
                  the report
                </label>
              )}
            </div>
          )}
        </fieldset>
        <p>
          Processed on this computer. The library stores reports, which can
          include labels and frequent values. File limit 128 MiB, JSON 16 MiB.
        </p>
        {error && <div role="alert">{error}</div>}
        <div className="buttons">
          <button type="button" disabled={busy} onClick={close}>
            Cancel
          </button>
          <button className="primary" type="submit" disabled={!file || busy}>
            {busy ? 'Profiling…' : 'Import'}
          </button>
        </div>
      </form>
    </dialog>
  );
}
