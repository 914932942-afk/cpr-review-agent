import { type ReactNode, useEffect, useRef, useState } from 'react';
import { entryTitle, type HistoryPage } from './HistoryPanel';
import Icon from './Icon';

export default function ReviewConversation({
  sessionId,
  runId,
  status,
  currentReply,
  disabled,
  onOpen,
  names,
  pendingMessage,
}: {
  sessionId: string | null;
  runId: string | null;
  status: string | undefined;
  currentReply: ReactNode;
  disabled: boolean;
  onOpen: (id: string) => void;
  names: Record<string, string>;
  pendingMessage: string;
}) {
  const [history, setHistory] = useState<HistoryPage | null>(null);
  const [unavailable, setUnavailable] = useState(false);
  const scroll = useRef<HTMLDivElement>(null);
  useEffect(() => {
    let disposed = false;
    setHistory(null);
    setUnavailable(false);
    if (sessionId)
      fetch(`/api/sessions/${encodeURIComponent(sessionId)}/history`)
        .then(async (r) => {
          if (!r.ok) throw new Error();
          return (await r.json()) as HistoryPage;
        })
        .then((value) => {
          if (!disposed) setHistory(value);
        })
        .catch(() => {
          if (!disposed) setUnavailable(true);
        });
    return () => {
      disposed = true;
    };
  }, [sessionId, runId, status]);
  useEffect(() => {
    const el = scroll.current;
    if (el) el.scrollTop = 0;
  }, [runId, status, history]);
  const current = history?.items.find((i) => i.run_id === runId);
  const older = current
    ? history?.items
        .filter((i) => i.created_at <= current.created_at && i.run_id !== runId)
        .slice(0, 2)
        .reverse() || []
    : [];
  const scopeDescription = current?.target_label_ids.length
    ? current.target_label_ids.length === Object.keys(names).length
      ? `全部 ${current.target_label_ids.length} 个类别`
      : current.target_label_ids.length > 2
        ? `${current.target_label_ids.length} 个所选类别`
        : current.target_label_ids.map((id) => names[id] || '所选类别').join('、')
    : '';
  const question =
    current?.message ||
    (current
      ? `${entryTitle(current)}${scopeDescription ? '：' + scopeDescription : ''}`
      : pendingMessage);
  return (
    <>
      <div className="conversation-toolbar">
        <span>
          <span className="small-dot" /> 本次练习
        </span>
        {history?.latest_recap && history.latest_recap.run_id !== runId && (
          <button disabled={disabled} onClick={() => onOpen(history.latest_recap!.run_id)}>
            <Icon name="bookmark" size={13} /> 最新摘要
          </button>
        )}
      </div>
      <div
        ref={scroll}
        className="conversation-scroll"
        aria-label="复盘对话"
        aria-live="polite"
      >
        {!!older.length && (
          <details className="earlier-conversation" key={runId}>
            <summary>
              <Icon name="clock" size={13} /> 本次练习的早期对话{' '}
              <Icon name="chevron" size={12} />
            </summary>
            {older.map((entry) => (
              <div className="past-exchange" key={entry.run_id}>
                <p className="user-message">{entry.message || entryTitle(entry)}</p>
                <button
                  className="saved-reply"
                  disabled={disabled}
                  onClick={() => onOpen(entry.run_id)}
                >
                  <Icon name="file" size={15} />
                  <span>
                    {entry.status === 'completed'
                      ? entryTitle(entry)
                      : entry.status === 'partially_completed'
                        ? '已保存部分复盘结果'
                        : entry.status === 'cancelled'
                          ? '已取消请求'
                          : '复盘记录'}
                    <small>打开已保存的对话</small>
                  </span>
                  <Icon name="chevron" size={13} />
                </button>
              </div>
            ))}
          </details>
        )}
        {runId && question && <p className="user-message current-question">{question}</p>}
        {currentReply || (
          <div className="assistant-welcome">
            <span className="welcome-mark">
              <Icon name="spark" size={25} />
            </span>
            <h3>一起回看这次练习</h3>
            <p>
              {sessionId
                ? '开始复盘后，你可以针对某项结果提问，或生成摘要留到下次练习前回顾。'
                : '请先添加一段练习视频。我可以帮你理解结果，并整理复盘摘要。'}
            </p>
            <div className="welcome-example">
              <Icon name="chat" size={15} />
              <span>“这项提示需要我重点看什么？”</span>
            </div>
          </div>
        )}
        {unavailable && (
          <p className="muted" role="status">
            暂时无法加载历史对话，当前复盘仍可查看。
          </p>
        )}
      </div>
    </>
  );
}
