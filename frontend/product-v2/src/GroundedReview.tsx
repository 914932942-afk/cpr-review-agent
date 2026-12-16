import { zh } from './zh';
import { useEffect, useState } from 'react';
import Icon from './Icon';

type Explanation = {
  mode: string;
  intent: string;
  summary: string;
  opening: string;
  scope_label_ids: number[];
  outside_scope_label_ids: number[];
  entries: {
    label_id: number;
    name: string;
    meaning: string;
    state: string;
    recorded_result: string;
    review_state?: string;
    uncalibrated_score: number;
    threshold: number;
    decision_note: string;
  }[];
  limitations: string[];
  next_steps: string[];
  source_execution_id: string;
  organisation_receipt: { code: string; called: boolean };
};
type Result = { status: string; review: Explanation | null; error_code: string | null };

export default function GroundedReview({
  reportId,
  onReplay,
}: {
  reportId: string | null;
  onReplay?: () => void;
}) {
  const [result, setResult] = useState<Result | null>(null);
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    let disposed = false;
    setResult(null);
    if (!reportId) return;
    fetch(`/api/reports/${encodeURIComponent(reportId)}/explanation`)
      .then(async (r) => {
        if (!r.ok) throw new Error('暂时无法提供解释');
        return (await r.json()) as Result;
      })
      .then((value) => {
        if (!disposed) setResult(value);
      })
      .catch(() => {
        if (!disposed)
          setResult({ status: 'unavailable', review: null, error_code: 'EXPLANATION_UNAVAILABLE' });
      });
    return () => {
      disposed = true;
    };
  }, [reportId, revision]);
  if (!reportId) return null;
  const review = result?.status === 'available' ? result.review : null;
  return (
    <section className="assistant-answer" aria-label="基于已核验记录的解释">
      <div className="answer-author">
        <span className="assistant-avatar">
          <Icon name="spark" size={14} />
        </span>
        <strong>复盘助手</strong>
      </div>
      {!result && <p className="muted">正在核对记录来源…</p>}
      {result && !review && (
        <div role="status">
          <p>
            {result.status === 'not_available'
              ? '这条早期记录没有保存解释。你可以针对结果提问，助手会根据现有依据生成解释。'
              : '暂时无法核验已保存的解释，你仍可查看结果和视频。'}
          </p>
          {result.status !== 'not_available' && (
            <button className="quiet" onClick={() => setRevision((v) => v + 1)}>
              重新加载解释
            </button>
          )}
        </div>
      )}
      {review && (
        <>
          <h3>
            {review.intent === 'summarise'
              ? '复盘摘要'
              : review.intent === 'analyse'
                ? '视频复盘'
                : review.scope_label_ids.length > 1
                  ? '所选结果'
                  : '已保存的分析结果'}
          </h3>
          <p>所选 <strong>{review.scope_label_ids.length}</strong> 个类别中，<strong>{review.entries.filter((e) => (e.review_state || e.state) === 'model_flagged').length}</strong> 项已标记。</p>
          {!!review.entries.filter((e) => e.review_state === 'uncertain').length && (
            <p className="answer-reliability" role="status">
              {review.entries.filter((e) => e.review_state === 'uncertain').length} 项待确认，未计入已标记项。
            </p>
          )}
          {(review.intent === 'explain' && review.entries.length <= 3
            ? review.entries
            : [
                ...review.entries.filter((e) => e.review_state === 'uncertain'),
                ...review.entries.filter(
                  (e) => e.state === 'model_flagged' && e.review_state !== 'uncertain',
                ),
              ].slice(0, 5)
          ).map((entry) => (
            <div className="answer-finding" key={entry.label_id}>
              <strong>{zh(entry.name)}</strong>
              <p>
                {zh(entry.meaning)}
              </p>
              <span
                className={`text-state ${(entry.review_state || entry.state) === 'model_flagged' ? 'text-state-flagged' : ''}`}
              >
                {entry.review_state === 'uncertain'
                  ? '待确认。已保存模型输出，但可靠性检查暂时无法支持明确结论。'
                  : (entry.review_state || entry.state) === 'not_evaluated'
                    ? '本次复盘未检查此类别。'
                    : entry.state === 'model_flagged'
                      ? '模型已标记此项，建议回看视频核对。'
                      : '模型未标记此项，不能据此确认动作正确。'}
              </span>
            </div>
          ))}
          {!!review.next_steps.length && (
            <div className="answer-next-step">
              <strong>下一步</strong>
              <p>{zh(review.next_steps[0])}</p>
              {onReplay && (
                <button className="quiet" onClick={onReplay}>
                  <Icon name="play" size={14} /> 回看视频
                </button>
              )}
            </div>
          )}
          <p className="answer-limit">
            {review.outside_scope_label_ids.length
              ? '本次回答仅涵盖所选类别。'
              : ''}
            以上提示针对整段视频，不能确认动作错误，也不能用作临床评估。
          </p>
          <div className="answer-source">
            <Icon name="check" size={13} /> 来源已核验 <span>·</span>{' '}
            {review.mode === 'model_organised_evidence'
              ? 'AI 辅助解读'
              : '来自已保存的结果'}
          </div>
        </>
      )}
    </section>
  );
}
