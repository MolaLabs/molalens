export type Entry = {
  id: string;
  name: string;
  kind: 'models' | 'datasets';
  version: number;
  info?: string;
  source: string;
  created: number;
  files: string[];
  panels?: string[];
  demo?: boolean;
  sha256?: string;
};
export type Navigate = (
  patch: Record<string, string>,
  replace?: boolean,
) => void;
export const fileUrl = (id: string, file = 'mola.json') =>
  '/files/' + encodeURIComponent(id) + '/' + file;
export const formats =
  '.csv,.tsv,.parquet,.arrow,.npz,.xyz,.wav,.mp4,.png,.jpg,.jpeg,.json,.onnx,.safetensors';
export async function read<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(path, { signal });
  if (!response.ok)
    throw Error('Could not open this report. Refresh to reload the library.');
  return response.json();
}
export async function send(file: File, form: FormData): Promise<string> {
  const params = new URLSearchParams({ file: file.name });
  for (const [k, v] of form)
    if (typeof v === 'string' && v.trim()) params.set(k, v.trim());
  const response = await fetch('/api/import?' + params, {
    method: 'POST',
    headers: { 'X-Mola-Import': '1' },
    body: file,
  });
  const result = await response.json();
  if (!response.ok) throw Error(result.error || 'Import failed.');
  return result.id;
}
