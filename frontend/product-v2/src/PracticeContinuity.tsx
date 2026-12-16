import { zh, practiceName } from './zh';
import { useEffect, useRef, useState } from 'react';
import Icon from './Icon';
import './practice-continuity.css';

type PreviousPractice = {
  report_id: string | null;
  kind?: string;
  session_id: string;
  video_name: string;
  created_at: number;
  label_ids: number[];
  same_video_file: boolean;
};
export type ContinuityState = {
  session_id: string;
  revision: number;
  locked: boolean;
  selection: { status: string; label_ids: number[]; source: PreviousPractice | null };
  candidates: PreviousPractice[];
  notebook_candidates?: (PreviousPractice & { notebook_revision: number })[];
};
type Recap = PreviousPractice & {
  recap: {
    summary: string;
    entries: { label_id: number; name: string; meaning: string; recorded_result: string }[];
  };
};
const when = (value: number) =>
  new Date(value * 1000).toLocaleString('zh-CN', {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });

export default function PracticeContinuityPanel({
  data,
  names,
  disabled,
  onUse,
  onUseNotebook,
}: {
  data: ContinuityState;
  names: Record<string, string>;
  disabled: boolean;
  onUse: (id: string | null, revision: number) => void;
  onUseNotebook: (sid: string, sourceRevision: number, revision: number) => void;
}) {
  const saved = data.selection.source;
  const choices = [
    ...new Map(
      [...(saved?.report_id ? [saved] : []), ...data.candidates].map((p) => [p.report_id, p]),
    ).values(),
  ];
  const [selected, setSelected] = useState(saved?.report_id || choices[0]?.report_id || '');
  const [selectedNotebook, setSelectedNotebook] = useState('');
  const notebookChoices = data.notebook_candidates || [];
  const notebook =
    notebookChoices.find((n) => n.session_id === selectedNotebook) || notebookChoices[0];
  const [preview, setPreview] = useState<Recap | null>(null);
  const [loading, setLoading] = useState(false),
    [error, setError] = useState('');
  const dialog = useRef<HTMLDialogElement>(null);
  const request = useRef<AbortController | null>(null);
  useEffect(() => () => request.current?.abort(), []);
  const item = choices.find((p) => p.report_id === selected) || choices[0];
  if (
    (!choices.length && !notebookChoices.length && data.selection.status === 'not_selected') ||
    (data.locked && data.selection.status === 'not_selected')
  )
    return null;
  async function view() {
    if (!item?.report_id) return;
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setPreview(null);
    setError('');
    setLoading(true);
    if (!dialog.current?.open) dialog.current?.showModal();
    try {
      const r = await fetch(
        `/api/sessions/${encodeURIComponent(data.session_id)}/continuity/recaps/${encodeURIComponent(item.report_id)}`,
        { signal: controller.signal },
      );
      if (!r.ok)
        throw new Error(
          '无法核验以往摘要，当前练习未发生变化。',
        );
      const result = (await r.json()) as Recap;
      if (!controller.signal.aborted) setPreview(result);
    } catch (e) {
      if (!controller.signal.aborted) setError((e as Error).message);
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  }
  const focus = (labels: number[]) => labels.map((id) => names[id] || '复盘类别').join('、');
  return (
    <>
      <section className="surface practice-continuity" aria-label="延续上次练习">
        <div className="continuity-heading">
          <Icon name="bookmark" size={19} />
          <div>
            <span className="card-step">历次练习</span>
            <h2>{saved ? '初始关注项' : '从以往练习继续'}</h2>
          </div>
        </div>
        <p>
          {data.locked
            ? '已记录初始关注项。以往笔记和结果仍保存在原练习中。'
            : '可从已保存的练习目标或以往摘要中选择本次关注项。'}
        </p>
        {data.selection.status === 'unavailable' && (
          <p role="status" className="reference-missing">
            无法核验已保存的关注项。请重新选择关注范围，或从头开始。
          </p>
        )}
        {saved && (
          <div className="continuity-saved" role="status">
            <Icon name="check" size={15} />
            <span>
              已保存的初始关注项： <strong>{focus(data.selection.label_ids)}</strong>
              <small>
                来源：{saved.kind === 'notebook' ? '练习清单：' : ''}
                {practiceName(saved.video_name)} · {when(saved.created_at)}。你可以调整本次关注范围。
              </small>
            </span>
          </div>
        )}
        {!!choices.length && (
          <>
            <label htmlFor="earlier-practice">以往摘要</label>
            <select
              id="earlier-practice"
              value={item?.report_id || ''}
              disabled={disabled || loading}
              onChange={(e) => setSelected(e.target.value)}
            >
              {choices.map((p) => (
                <option key={p.report_id} value={p.report_id || ''}>
                  {practiceName(p.video_name)} · {when(p.created_at)}
                </option>
              ))}
            </select>
            {item && (
              <p className="continuity-scope">
                复盘范围： {focus(item.label_ids)}
                {item.same_video_file && (
                  <span>与当前练习使用同一视频文件，记录相互独立。</span>
                )}
              </p>
            )}
            <div className="continuity-actions">
              {!data.locked && (
                <button
                  className="secondary"
                  disabled={disabled || !item || saved?.report_id === item.report_id}
                  onClick={() => item && onUse(item.report_id, data.revision)}
                >
                  <Icon name="arrow" size={15} /> 使用这些关注项
                </button>
              )}
              <button className="quiet" disabled={loading || !item} onClick={() => void view()}>
                <Icon name="file" size={15} /> 查看以往摘要
              </button>
              {!data.locked && data.selection.status !== 'not_selected' && (
                <button
                  className="quiet"
                  disabled={disabled}
                  onClick={() => onUse(null, data.revision)}
                >
                  从头开始
                </button>
              )}
            </div>
          </>
        )}
        {!data.locked && !!notebookChoices.length && (
          <div className="notebook-goals">
            <label htmlFor="saved-next-goals">已保存的下次练习目标</label>
            <select
              id="saved-next-goals"
              value={notebook?.session_id || ''}
              disabled={disabled}
              onChange={(e) => setSelectedNotebook(e.target.value)}
            >
              {notebookChoices.map((n) => (
                <option key={n.session_id} value={n.session_id || ''}>
                  {practiceName(n.video_name)} · {when(n.created_at)}
                </option>
              ))}
            </select>
            {notebook && (
              <p className="continuity-scope">所选目标： {focus(notebook.label_ids)}</p>
            )}
            <button
              className="secondary"
              disabled={disabled || !notebook}
              onClick={() =>
                notebook &&
                onUseNotebook(notebook.session_id, notebook.notebook_revision, data.revision)
              }
            >
              <Icon name="arrow" size={15} /> 使用这些目标
            </button>
          </div>
        )}
        {!choices.length && !data.locked && data.selection.status !== 'not_selected' && (
          <button
            className="secondary"
            disabled={disabled}
            onClick={() => onUse(null, data.revision)}
          >
            从头开始
          </button>
        )}
        <p className="continuity-limit">
          仅沿用你选择的类别。以往结果只对应原视频，不能用于判断本次练习是否进步。
        </p>
      </section>
      <dialog
        ref={dialog}
        className="previous-recap-dialog"
        aria-label="上次练习摘要"
        onClose={() => {
          request.current?.abort();
          setLoading(false);
        }}
        onClick={(e) => {
          if (e.target === e.currentTarget) dialog.current?.close();
        }}
      >
        <div className="previous-recap-header">
          <div>
            <span className="card-step">仅对应以往视频</span>
            <h2>上次练习摘要</h2>
          </div>
          <button
            className="icon-button"
            aria-label="关闭以往摘要"
            onClick={() => dialog.current?.close()}
          >
            <Icon name="close" size={19} />
          </button>
        </div>
        {loading && <p role="status">正在核验以往记录…</p>}
        {error && (
          <p role="status">
            {error}{' '}
            <button className="quiet" onClick={() => void view()}>
              重新加载摘要
            </button>
          </p>
        )}
        {preview && (
          <>
            <p className="previous-video-name">
              <strong>{practiceName(preview.video_name)}</strong> · {when(preview.created_at)}
            </p>
            <p className="previous-recap-notice">
              这些结果仅对应以往视频，无法说明当前练习的表现或进步情况。
            </p>
            <p>{zh(preview.recap.summary)}</p>
            {preview.recap.entries.map((e) => (
              <article className="previous-recap-entry" key={e.label_id}>
                <h3>{names[e.label_id] || zh(e.name)}</h3>
                <p>{zh(e.meaning)}</p>
                <span>{zh(e.recorded_result)}</span>
              </article>
            ))}
            <a
              className="secondary"
              href={`/api/reports/${encodeURIComponent(preview.report_id || '')}/export`}
              target="_blank"
              rel="noreferrer"
            >
              打开以往报告 <Icon name="arrow" size={14} />
            </a>
          </>
        )}
      </dialog>
    </>
  );
}
