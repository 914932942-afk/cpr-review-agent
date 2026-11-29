import { useEffect, useRef, useState, type MouseEvent } from 'react';
import Icon from './Icon';

class ExportError extends Error {}

export default function ReportExport({ reportId }: { reportId: string }) {
  const url = '/api/reports/' + encodeURIComponent(reportId) + '/export';
  const filename = 'CPR-review-' + reportId.slice(0, 8) + '.html';
  const current = useRef<AbortController | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  useEffect(
    () => () => {
      current.current?.abort();
      current.current = null;
    },
    [],
  );

  async function download(event: MouseEvent<HTMLAnchorElement>) {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    if (current.current) return;
    const controller = new AbortController();
    current.current = controller;
    setLoading(true);
    setError('');
    const timer = window.setTimeout(() => controller.abort(), 30000);
    try {
      const response = await fetch(url, { signal: controller.signal, cache: 'no-store' });
      if (!response.ok) throw new ExportError('Export is unavailable. Try Export review again.');
      if (
        response.headers.get('Content-Type')?.split(';')[0] !== 'text/html' ||
        response.headers.get('X-CPR-Report-ID') !== reportId
      ) {
        throw new ExportError('Could not verify this report. Try Export review again.');
      }
      const blob = await response.blob();
      if (!blob.size)
        throw new ExportError('Export returned an empty report. Try Export review again.');
      if (current.current !== controller) return;
      const objectUrl = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = objectUrl;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(objectUrl), 30000);
    } catch (cause) {
      if (current.current === controller)
        setError(
          cause instanceof ExportError
            ? cause.message
            : 'Export was interrupted. Check your connection and try Export review again.',
        );
    } finally {
      window.clearTimeout(timer);
      if (current.current === controller) {
        current.current = null;
        setLoading(false);
      }
    }
  }

  return (
    <div className="report-download">
      <a
        className="button secondary export-review"
        href={url}
        download={filename}
        aria-busy={loading}
        onClick={download}
      >
        <Icon name="download" size={17} /> {loading ? 'Preparing export…' : 'Export review'}
      </a>
      {error && <p role="alert">{error}</p>}
    </div>
  );
}
