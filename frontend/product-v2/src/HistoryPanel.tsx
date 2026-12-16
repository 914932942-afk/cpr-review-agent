import { practiceName } from './zh';
import { useEffect, useRef, useState } from 'react';
import Icon from './Icon';

export type Workspace = {
  session_id: string;
  asset_id: string | null;
  clip_id: string | null;
  name: string;
  bundle_compatible?: boolean;
  source_report_id?: string | null;
};
type SavedWorkspace = Workspace & {
  last_active_at: number;
  latest_run_id: string | null;
  latest_status: string | null;
};
export type HistoryEntry = {
  turn_id: string;
  run_id: string;
  created_at: number;
  message: string;
  intent: string | null;
  target_label_ids: number[];
  status: string;
  error_code: string | null;
  report_id: string | null;
  title: string | null;
  summary: string | null;
};
export type HistoryPage = {
  items: HistoryEntry[];
  has_more: boolean;
  next_before_turn_id: string | null;
  latest_recap?: { run_id: string; scope_label_ids: number[]; created_at: number } | null;
};
const titles: Record<string, string> = {
  show_example: '对照参考视频',
  analyse: '视频复盘',
  explain: '结果解读',
  summarise: '已保存的摘要',
  verify: '结果复核',
  manage_memory: '关注项设置',
};
export const entryTitle = (entry: HistoryEntry) => titles[entry.intent || ''] || '复盘请求';
export const statusLabel = (state: string | null) =>
  state === 'completed'
    ? '已保存'
    : state === 'partially_completed'
      ? '部分检查'
      : state === 'waiting_user'
        ? '待确认'
        : state === 'cancelled'
          ? '已取消'
          : state === 'failed' || state === 'rejected'
            ? '未完成'
            : state
              ? '进行中'
              : '待复盘';
const date = (value: number) =>
  new Date(value * 1000).toLocaleDateString('zh-CN', { month: 'short', day: 'numeric' });
async function get<T>(url: string): Promise<T> {
  const r = await fetch('/api' + url);
  if (!r.ok) throw new Error('加载复盘记录失败，请重试。');
  return (await r.json()) as T;
}

export default function HistoryPanel({
  workspace,
  runId,
  refreshKey,
  disabled,
  names,
  onOpen,
}: {
  workspace: Workspace | null;
  runId: string | null;
  refreshKey: string;
  disabled: boolean;
  names: Record<string, string>;
  onOpen: (ws: Workspace, id: string | null) => void;
}) {
  const [saved, setSaved] = useState<SavedWorkspace[]>([]),
    [page, setPage] = useState<HistoryPage | null>(null);
  const [error, setError] = useState(''),
    [loading, setLoading] = useState(false),
    [revision, setRevision] = useState(0),
    [showAll, setShowAll] = useState(false);
  const [query, setQuery] = useState('');
  const [historyError, setHistoryError] = useState('');
  const [libraryReady, setLibraryReady] = useState(false);
  const matching = saved.filter((item) =>
    (item.name + ' ' + practiceName(item.name))
      .normalize('NFKC')
      .toLocaleLowerCase()
      .includes(query.trim().normalize('NFKC').toLocaleLowerCase()),
  );
  const sid = workspace?.session_id;
  const currentSid = useRef(sid);
  currentSid.current = sid;
  useEffect(() => {
    let disposed = false;
    get<SavedWorkspace[]>('/workspaces')
      .then((value) => {
        if (!disposed) {
          setSaved(value);
          setLibraryReady(true);
          setError('');
        }
      })
      .catch((e) => {
        if (!disposed) setError(e.message);
      });
    return () => {
      disposed = true;
    };
  }, [sid, refreshKey, revision]);
  useEffect(() => {
    let disposed = false;
    setPage(null);
    setHistoryError('');
    setLoading(false);
    if (sid)
      get<HistoryPage>(`/sessions/${encodeURIComponent(sid)}/history`)
        .then((value) => {
          if (!disposed) setPage(value);
        })
        .catch((e) => {
          if (!disposed) setHistoryError(e.message);
        });
    return () => {
      disposed = true;
    };
  }, [sid, refreshKey, revision]);
  async function older() {
    if (!sid || !page?.next_before_turn_id) return;
    setLoading(true);
    try {
      const value = await get<HistoryPage>(
        `/sessions/${encodeURIComponent(sid)}/history?before_turn_id=${encodeURIComponent(page.next_before_turn_id)}`,
      );
      if (currentSid.current === sid) {
        setPage((previous) =>
          previous === page ? { ...value, items: [...page.items, ...value.items] } : previous,
        );
        setHistoryError('');
      }
    } catch (e) {
      if (currentSid.current === sid) setHistoryError((e as Error).message);
    } finally {
      if (currentSid.current === sid) setLoading(false);
    }
  }
  return (
    <section className="session-library" aria-label="已保存的练习">
      <div className="sidebar-section-heading">
        <h2>我的练习</h2>
        <button
          className="icon-button"
          aria-label="刷新练习列表"
          disabled={disabled || loading}
          onClick={() => setRevision((v) => v + 1)}
        >
          <Icon name="refresh" size={15} />
        </button>
      </div>
      {!!saved.length && (
        <label className="library-search">
          <span className="sr-only">搜索已保存的练习</span>
          <input
            aria-label="搜索已保存的练习"
            placeholder="按视频名称搜索…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            type="search"
          />
        </label>
      )}
      {error && (
        <p className="inline-error" role="status">
          {error}
        </p>
      )}
      {libraryReady && !error && !saved.length && (
        <div className="library-empty">
          <Icon name="clock" />
          <p>保存的练习会显示在这里。</p>
        </div>
      )}
      <div className="session-list">
        {matching.slice(0, showAll || query.trim() ? 50 : 7).map((item) => (
          <button
            key={item.session_id}
            data-session-id={item.session_id}
            className={`session-item ${sid === item.session_id ? 'active' : ''}`}
            disabled={disabled || loading}
            onClick={() => onOpen(item, item.latest_run_id)}
            aria-current={sid === item.session_id ? 'page' : undefined}
          >
            <span className="session-glyph">
              <Icon name="play" size={15} />
            </span>
            <span className="session-copy">
              <strong title={practiceName(item.name)}>{practiceName(item.name)}</strong>
              <small>
                {date(item.last_active_at)} <i>·</i> {statusLabel(item.latest_status)}
              </small>
            </span>
          </button>
        ))}
      </div>
      {!!saved.length && !matching.length && (
        <p className="library-no-match">
          没有找到同名练习。{' '}
          <button className="sidebar-text-button" onClick={() => setQuery('')}>
            清空搜索
          </button>
        </p>
      )}
      {saved.length > 7 && !query.trim() && (
        <button className="sidebar-text-button" onClick={() => setShowAll((v) => !v)}>
          {showAll ? '收起练习列表' : `查看最近的练习（${saved.length}）`}
        </button>
      )}
      {saved.length >= 50 && (
        <p className="sidebar-caption">仅搜索最近 50 次练习。</p>
      )}
      {workspace?.bundle_compatible === false && (
        <p className="inline-error">
          这是一条早期记录。你可以查看已保存的内容，或重新添加视频开始复盘。
        </p>
      )}
      {sid && (
        <details className="session-history" key={sid}>
          <summary>
            <Icon name="clock" size={15} /> 复盘历史 <Icon name="chevron" size={14} />
          </summary>
          {historyError && (
            <p className="inline-error" role="status">
              {historyError}{' '}
              <button className="quiet" onClick={() => setRevision((v) => v + 1)}>
                重新加载历史记录
              </button>
            </p>
          )}
          <ol>
            {page?.items.map((entry) => (
              <li key={entry.turn_id} data-run-id={entry.run_id}>
                <button
                  className={runId === entry.run_id ? 'viewing' : ''}
                  disabled={disabled || loading || runId === entry.run_id}
                  onClick={() => workspace && onOpen(workspace, entry.run_id)}
                >
                  <strong>{entryTitle(entry)}</strong>
                  <span>
                    {entry.target_label_ids.length
                      ? entry.target_label_ids
                          .slice(0, 2)
                          .map((i) => names[i] || '所选类别')
                          .join(' · ')
                      : statusLabel(entry.status)}
                  </span>
                  <small>
                    {date(entry.created_at)} · {statusLabel(entry.status)}
                    {runId === entry.run_id ? ' · 正在查看' : ''}
                  </small>
                </button>
              </li>
            ))}
          </ol>
          {page?.items.length === 0 && (
            <p className="sidebar-caption">本次练习还没有复盘记录。</p>
          )}
          {page?.has_more && (
            <button
              className="sidebar-text-button"
              disabled={disabled || loading}
              onClick={() => void older()}
            >
              {loading ? '正在加载…' : '加载更早的记录'}
            </button>
          )}
        </details>
      )}
    </section>
  );
}
