import { zh, practiceName } from './zh';
import { useEffect, useRef, useState } from 'react';
import Icon from './Icon';
import './review-workspace.css';

type RecordInfo = {
  report_id: string;
  session_id: string;
  asset_id: string;
  video_name: string;
  created_at: number;
  scope_label_ids: number[];
  source_available?: boolean;
};
type Comparison = {
  status: string;
  reason?: string;
  left: RecordInfo;
  right: RecordInfo;
  common_label_ids?: number[];
  left_only_label_ids?: number[];
  right_only_label_ids?: number[];
  same_video_file?: boolean;
  rows: { label_id: number; name: string; left_state: string; right_state: string }[];
};
const date = (n: number) =>
  new Date(n * 1000).toLocaleString('zh-CN', {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
const state = (s: string) =>
  s === 'model_flagged' ? '已标记' : s === 'not_flagged' ? '未标记' : '待确认';
const reasons: Record<string, string> = {
  SAME_PRACTICE: '请选择另一次练习的报告。',
  DIFFERENT_MODEL_VERSION: '两份报告使用的模型版本不同，无法比较。',
  SOURCE_UNAVAILABLE: '其中一份报告的来源不可用，暂时无法比较。',
  NO_SHARED_SCOPE: '两份报告没有共同检查的类别。',
};

export default function ReviewComparison({ reportId }: { reportId: string }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [options, setOptions] = useState<RecordInfo[]>([]);
  const [selected, setSelected] = useState('');
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [listRevision, setListRevision] = useState(0);
  const [comparisonRevision, setComparisonRevision] = useState(0);
  const [result, setResult] = useState<Comparison | null>(null);
  function close() {
    dialog.current?.querySelectorAll('video').forEach((v) => v.pause());
    dialog.current?.close();
    setOpen(false);
  }
  useEffect(() => {
    if (!open) return;
    const ctrl = new AbortController();
    setLoading(true);
    setError('');
    setResult(null);
    setOptions([]);
    setSelected('');
    fetch(`/api/reports/${encodeURIComponent(reportId)}/comparison-options`, {
      signal: ctrl.signal,
    })
      .then(async (r) => {
        if (!r.ok) throw Error('无法加载已保存的报告。');
        return r.json();
      })
      .then((v) => {
        if (!ctrl.signal.aborted) {
          if (v.current?.report_id !== reportId || !Array.isArray(v.items))
            throw Error('无法核验本次练习的报告列表。');
          setOptions(v.items);
          if (v.status !== 'available') setError(reasons.SOURCE_UNAVAILABLE);
        }
      })
      .catch((e) => {
        if (!ctrl.signal.aborted) setError(e.message);
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });
    return () => ctrl.abort();
  }, [reportId, open, listRevision]);
  useEffect(() => {
    if (!open || !selected) return;
    const ctrl = new AbortController();
    setLoading(true);
    setResult(null);
    setError('');
    const params = new URLSearchParams({ left_report_id: selected, right_report_id: reportId });
    fetch(`/api/review-comparison?${params}`, { signal: ctrl.signal })
      .then(async (r) => {
        if (!r.ok) throw Error('无法核验本次对比结果。');
        return r.json();
      })
      .then((v) => {
        if (ctrl.signal.aborted) return;
        if (v.left?.report_id !== selected || v.right?.report_id !== reportId)
          throw Error('返回的对比结果与所选记录不符。');
        setResult(v);
      })
      .catch((e) => {
        if (!ctrl.signal.aborted) setError(e.message);
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoading(false);
      });
    return () => ctrl.abort();
  }, [reportId, selected, open, comparisonRevision]);
  return (
    <>
      <button
        className="quiet compare-records-button"
        onClick={() => {
          setOpen(true);
          dialog.current?.showModal();
        }}
      >
        <Icon name="file" size={16} /> 对比练习记录
      </button>
      <dialog
        ref={dialog}
        className="record-comparison-dialog"
        aria-label="练习记录对比"
        onCancel={() => setOpen(false)}
        onClose={() => {
          dialog.current?.querySelectorAll('video').forEach((v) => v.pause());
          setOpen(false);
        }}
        onClick={(e) => {
          if (e.target === e.currentTarget) close();
        }}
      >
        <div className="review-dialog-heading">
          <div>
            <span className="card-step">两次已保存的练习</span>
            <h2>对比记录</h2>
          </div>
          <button className="icon-button" aria-label="关闭记录对比" onClick={close}>
            <Icon name="close" size={20} />
          </button>
        </div>
        <p>
          回看两段视频，对比双方都检查过的类别。两次练习的记录相互独立。
        </p>
        <label htmlFor="comparison-record">对比对象</label>
        <select
          id="comparison-record"
          value={selected}
          disabled={loading && !options.length}
          onChange={(e) => {
            setResult(null);
            setError('');
            setLoading(Boolean(e.target.value));
            setSelected(e.target.value);
          }}
        >
          <option value="">选择已保存的报告</option>
          {options.map((o) => (
            <option key={o.report_id} value={o.report_id} disabled={!o.source_available}>
              {practiceName(o.video_name)} · {date(o.created_at)} · {o.scope_label_ids.length} 个类别
              {o.source_available ? '' : ' · 来源不可用'}
            </option>
          ))}
        </select>
        {loading && <p role="status">正在核验记录…</p>}
        {error && (
          <p role="status" className="workspace-message">
            {error}
            <button
              className="quiet"
              onClick={() =>
                selected ? setComparisonRevision((v) => v + 1) : setListRevision((v) => v + 1)
              }
            >
              {selected ? '重新对比' : '重新加载记录'}
            </button>
          </p>
        )}
        {!loading && !error && !options.some((o) => o.source_available) && (
          <p>暂无其他可供对比的已核验报告。</p>
        )}
        {result && result.status !== 'available' && (
          <p role="status" className="workspace-message">
            {reasons[result.reason || ''] || '这两份报告无法对比。'}
          </p>
        )}
        {result?.status === 'available' && (
          <>
            {result.same_video_file && (
              <p className="workspace-message">
                两次练习使用同一视频文件，分别保存了两条记录。
              </p>
            )}
            <div className="record-videos">
              {[result.left, result.right].map((r, i) => (
                <article key={r.report_id}>
                  <span className="card-step">{i ? '当前记录' : '对比记录'}</span>
                  <h3>{practiceName(r.video_name)}</h3>
                  <p>{date(r.created_at)}</p>
                  <video
                    controls
                    preload="metadata"
                    playsInline
                    src={`/api/assets/${encodeURIComponent(r.asset_id)}/media`}
                    aria-label={i ? '当前练习视频' : '对比练习视频'}
                  />
                </article>
              ))}
            </div>
            <h3>
              {result.rows.length} 个共同检查的类别
            </h3>
            <p className="workspace-footnote">
              此表比较模型原始标记。校准后需要再次确认的类别见复盘概览。
            </p>
            <div className="record-table-wrap">
              <table className="record-table">
                <thead>
                  <tr>
                    <th>类别</th>
                    <th>对比记录</th>
                    <th>当前记录</th>
                  </tr>
                </thead>
                <tbody>
                  {result.rows.map((r) => (
                    <tr key={r.label_id}>
                      <th scope="row">{zh(r.name)}</th>
                      <td className={r.left_state === 'model_flagged' ? 'record-flag' : ''}>
                        {state(r.left_state)}
                      </td>
                      <td className={r.right_state === 'model_flagged' ? 'record-flag' : ''}>
                        {state(r.right_state)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {!!(
              (result.left_only_label_ids?.length || 0) + (result.right_only_label_ids?.length || 0)
            ) && (
              <p className="workspace-footnote">
                未纳入对比： {result.left_only_label_ids?.length || 0} 个类别仅在对比报告中检查， {result.right_only_label_ids?.length || 0} 个类别仅在当前报告中检查。
              </p>
            )}
            <p className="workspace-footnote">
              这些记录不能用于衡量进步或评估能力。未标记不代表 CPR 动作正确。两段视频可分别播放。
            </p>
          </>
        )}
      </dialog>
    </>
  );
}
