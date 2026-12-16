import { statusLabel } from './HistoryPanel';
import { zh } from './zh';
import { useEffect, useState } from 'react';

type Entry = {
  run_id: string;
  intent: string | null;
  status: string;
  message: string;
  title: string | null;
  target_label_ids: number[];
};
type Page = {
  items: Entry[];
  latest_recap: { run_id: string; scope_label_ids: number[]; created_at: number } | null;
};

export default function ReviewTrail({
  sessionId,
  runId,
  refreshKey,
  scope,
  disabled,
  onExplain,
  onSummary,
  onOpen,
}: {
  sessionId: string;
  runId: string | null;
  refreshKey: string;
  scope: number[];
  disabled: boolean;
  onExplain: () => void;
  onSummary: () => void;
  onOpen: (id: string) => void;
}) {
  const [page, setPage] = useState<Page | null>(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    let disposed = false;
    setPage(null);
    setError(false);
    fetch(`/api/sessions/${encodeURIComponent(sessionId)}/history`)
      .then(async (r) => {
        if (!r.ok) throw new Error('历史记录暂不可用');
        return (await r.json()) as Page;
      })
      .then((value) => {
        if (!disposed) setPage(value);
      })
      .catch(() => {
        if (!disposed) setError(true);
      });
    return () => {
      disposed = true;
    };
  }, [sessionId, refreshKey]);
  return (
    <section className="review-trail" aria-label="继续复盘">
      <h4>继续本次复盘</h4>
      <p className="small-note">
        当前查看范围： {scope.map((i) => `#${i}`).join(', ') || '暂无结果'}。追问会复用已保存的分析结果。每次请求完成后会自动保存。
      </p>
      <div className="button-row">
        <button disabled={disabled || !scope.length} onClick={onExplain}>
          解释当前结果
        </button>
        <button disabled={disabled || !scope.length} onClick={onSummary}>
          总结当前结果
        </button>
        {page?.latest_recap && (
          <button
            disabled={disabled || page.latest_recap.run_id === runId}
            onClick={() => onOpen(page.latest_recap!.run_id)}
          >
            打开最新摘要
          </button>
        )}
      </div>
      {page?.latest_recap && (
        <p className="small-note">
          最新摘要： {page.latest_recap.scope_label_ids.map((i) => `#${i}`).join(', ')} ·{' '}
          {new Date(page.latest_recap.created_at * 1000).toLocaleString('zh-CN')}。
        </p>
      )}
      {error && (
        <p className="small-note" role="status">
          暂时无法读取复盘记录，请刷新历史记录。
        </p>
      )}
      {!!page?.items.length && (
        <details className="review-trail-details" open>
          <summary>当前视频的近期复盘记录</summary>
          <ol>
            {page.items
              .slice(0, 5)
              .reverse()
              .map((entry) => (
                <li key={entry.run_id} className={entry.run_id === runId ? 'current' : ''}>
                  <div>
                    <strong>
                      {entry.message ||
                        {
                          explain: '解释已保存的结果',
                          summarise: '总结已保存的结果',
                          analyse: '回看视频',
                          manage_memory: '更新关注项',
                        }[entry.intent || ''] ||
                        '复盘请求'}
                    </strong>
                    <small>
                      {entry.target_label_ids.length
                        ? entry.target_label_ids.map((i) => `#${i}`).join(', ')
                        : '以保存的结果范围为准'}{' '}
                      · {statusLabel(entry.status)}
                    </small>
                    <small>{zh(entry.title || '') || '暂无已完成的回复'}</small>
                  </div>
                  <button
                    disabled={disabled || entry.run_id === runId}
                    onClick={() => onOpen(entry.run_id)}
                  >
                    {entry.run_id === runId ? '当前' : '重新打开'}
                  </button>
                </li>
              ))}
          </ol>
          <p className="small-note">
            此处显示最近五次请求。完整历史包含更早、失败或已取消的请求。重新打开记录时会恢复对应的复盘范围。
          </p>
        </details>
      )}
    </section>
  );
}
