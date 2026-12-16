import { practiceName } from './zh';
import Icon from './Icon';
export type BoundContext = {
  session_id: string;
  video_name: string | null;
  source_status: 'available' | 'unavailable' | 'none';
  source_error_code: string | null;
  active_label_ids: number[];
  source: { report_id: string; execution_id: string } | null;
};
export default function ContextPanel({
  context,
  labelNames,
  error,
  onRetry,
  activity,
}: {
  context: BoundContext | null;
  labelNames: Record<string, string>;
  error: string;
  onRetry: () => void;
  activity?: 'reviewing' | 'waiting';
}) {
  return (
    <div
      className={`review-context ${error || context?.source_status === 'unavailable' ? 'context-warning' : ''}`}
      aria-label="当前复盘上下文"
    >
      <Icon name={error || context?.source_status === 'unavailable' ? 'info' : 'file'} size={17} />
      <div>
        {error ? (
          <>
            <strong>复盘已暂停</strong>
            <p>暂时无法确认当前记录的来源。</p>
            <button className="quiet" onClick={onRetry}>
              重新核对来源
            </button>
          </>
        ) : context ? (
          <>
            <strong>{practiceName(context.video_name || "") || '练习视频'}</strong>
            <p>
              {context.source_status === 'available'
                ? `正在讨论：${context.active_label_ids.length === 1 ? labelNames[context.active_label_ids[0]] : `${context.active_label_ids.length} 个类别`}`
                : context.source_status === 'unavailable'
                  ? '暂时无法读取分析依据，请选择其他记录。'
                  : activity === 'reviewing'
                    ? '正在复盘'
                    : activity === 'waiting'
                      ? '等待你确认'
                      : context.active_label_ids.length
                        ? '已选择初始关注项，可以开始首次复盘'
                        : '可以开始首次复盘'}
            </p>
          </>
        ) : (
          <p>正在准备复盘…</p>
        )}
      </div>
    </div>
  );
}
