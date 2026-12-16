import { useEffect, useRef, useState, type MouseEvent } from 'react';
import Icon from './Icon';

class ExportError extends Error {}

export default function ReportExport({ reportId }: { reportId: string }) {
  const url = '/api/reports/' + encodeURIComponent(reportId) + '/export';
  const filename = 'CPR-复盘报告-' + reportId.slice(0, 8) + '.html';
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
      if (!response.ok) throw new ExportError('暂时无法导出，请重试。');
      if (
        response.headers.get('Content-Type')?.split(';')[0] !== 'text/html' ||
        response.headers.get('X-CPR-Report-ID') !== reportId
      ) {
        throw new ExportError('无法核验该报告，请重新导出。');
      }
      const blob = await response.blob();
      if (!blob.size)
        throw new ExportError('导出的报告为空，请重试。');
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
            : '导出中断，请检查网络连接后重试。',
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
        <Icon name="download" size={17} /> {loading ? '正在生成报告…' : '导出报告'}
      </a>
      {error && <p role="alert">{error}</p>}
    </div>
  );
}
