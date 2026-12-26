import { zh } from './zh';
import { useEffect, useState } from 'react';
import Icon from './Icon';
import { reviewState as effectiveState } from './reviewClient';
export type Claim = { label_id: number; name: string; state: string; uncalibrated_score: number };
type Evidence = {
  findings: (Claim & { threshold: number; decision_note: string })[];
  assessed_label_ids: number[];
};
type Result = { status: string; review: Evidence | null; error_code: string | null };
export default function EvidencePanel({
  reportId,
  claims,
  assessment,
  disabled = false,
  onExplain,
}: {
  reportId: string | null;
  claims: Claim[];
  assessment?: {
    states: Record<string, string>;
    calibrated_probabilities?: Record<string, number>;
  } | null;
  disabled?: boolean;
  onExplain?: (id: number) => void;
}) {
  const [result, setResult] = useState<Result | null>(null);
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    let disposed = false;
    setResult(null);
    if (reportId)
      fetch(`/api/reports/${encodeURIComponent(reportId)}/evidence`)
        .then(async (r) => {
          if (!r.ok) throw new Error();
          return (await r.json()) as Result;
        })
        .then((value) => {
          if (!disposed) setResult(value);
        })
        .catch(() => {
          if (!disposed)
            setResult({ status: 'unavailable', review: null, error_code: 'EVIDENCE_UNAVAILABLE' });
        });
    return () => {
      disposed = true;
    };
  }, [reportId, revision]);
  const evidence = result?.status === 'available' ? result.review : null;
  const reviewState = (claim: Claim) => effectiveState(claim, assessment);
  const uncertain = claims.filter((c) => reviewState(c) === 'uncertain');
  const flagged = claims.filter((c) => reviewState(c) === 'model_flagged');
  const others = claims.filter((c) => reviewState(c) === 'not_flagged');
  const unchecked = claims.filter((c) => reviewState(c) === 'not_evaluated');
  function finding(claim: Claim) {
    const record = evidence?.findings.find((f) => f.label_id === claim.label_id);
    return (
      <article
        className={`finding-card ${reviewState(claim) === 'uncertain' ? 'needs-review' : reviewState(claim) === 'model_flagged' ? 'is-flagged' : ''}`}
        key={claim.label_id}
      >
        <div className="finding-card-heading">
          <span className="finding-symbol">
            <Icon name={claim.state === 'model_flagged' ? 'info' : 'file'} size={19} />
          </span>
          <div>
            <h3>{zh(claim.name)}</h3>
            <span className="finding-status">
              {reviewState(claim) === 'uncertain'
                ? '待确认'
                : reviewState(claim) === 'not_evaluated'
                  ? '未检查'
                  : reviewState(claim) === 'model_flagged'
                    ? '已标记'
                    : '未标记'}
            </span>
          </div>
          {onExplain && (
            <button
              className="finding-ask"
              disabled={disabled || !evidence || reviewState(claim) === 'not_evaluated'}
              onClick={() => onExplain(claim.label_id)}
              aria-label={`解释：${zh(claim.name)}`}
            >
              查看解释 <Icon name="arrow" size={15} />
            </button>
          )}
        </div>
        {reviewState(claim) === 'uncertain' && (
          <p className="reliability-message">
            现有依据不足以得出可靠结论。模型原始结果：{' '}
            {claim.state === 'model_flagged' ? '已标记' : '未标记'}。请回看视频并对照分析依据。
          </p>
        )}
        {record && (
          <details className="finding-evidence">
            <summary>
              查看判断依据 <Icon name="chevron" size={13} />
            </summary>
            <p>{zh(record.decision_note)}</p>
            <div className="evidence-scale" aria-hidden="true">
              <i
                style={{ width: `${Math.max(0, Math.min(1, record.uncalibrated_score)) * 100}%` }}
              />
              <span style={{ left: `${Math.max(0, Math.min(1, record.threshold)) * 100}%` }} />
            </div>
            <dl>
              <div>
                <dt>分支原始分数</dt>
                <dd>{record.uncalibrated_score.toFixed(4)}</dd>
              </div>
              <div>
                <dt>分支阈值</dt>
                <dd>{record.threshold.toFixed(4)}</dd>
              </div>
              {assessment?.calibrated_probabilities?.[claim.label_id] !== undefined && (
                <div>
                  <dt>校准后的类别估计值</dt>
                  <dd>{(assessment.calibrated_probabilities[claim.label_id] * 100).toFixed(1)}%</dd>
                </div>
              )}
            </dl>
            <p>
              分支原始分数未经校准，不代表 CPR 动作正确的概率。仅凭这些数值无法完整解释融合结果，也无法定位错误发生的时间。
            </p>
          </details>
        )}
      </article>
    );
  }
  return (
    <section className="findings-list" aria-label="已保存的结果与依据">
      {!result && <p className="muted">正在核对已保存的分析依据…</p>}
      {result && !evidence && (
        <div className="evidence-unavailable" role="status">
          <Icon name="info" size={17} />
          {result.error_code === 'RESULT_PIPELINE_MISMATCH' ||
          result.error_code === 'RESULT_BUNDLE_MISMATCH' ? (
            <p>此报告来自旧版模型，可查看和导出。要核对新版依据或继续分析，请用原视频新建练习。</p>
          ) : result.error_code === 'RESULT_MEDIA_MISMATCH' ? (
            <p>视频与保存的报告不匹配。请核对原视频并新建练习。</p>
          ) : (
            <>
              <p>暂时无法核实来源。请重新连接并重试，核验通过后才能查看解释。</p>
              <button className="quiet evidence-retry" onClick={() => setRevision((v) => v + 1)}>
                重新核验依据
              </button>
            </>
          )}
        </div>
      )}
      {!!uncertain.length && (
        <div
          className="reliability-group"
          role="region"
          aria-label="待确认的类别"
        >
          <h3>
            待确认 <span>{uncertain.length}</span>
          </h3>
          <p>这些类别暂时无法可靠判断，下方保留了模型原始结果。</p>
          {uncertain.map(finding)}
        </div>
      )}
      {flagged.length ? (
        flagged.map(finding)
      ) : (
        <div className="no-flags">
          <Icon name="info" />
          <p>
            {uncertain.length
              ? '请先回看上方待确认的类别，再判断本次练习表现。'
              : '所选类别中没有标记项。'}
            <small>
              这并不表示 CPR 动作完全正确。你仍可查看下方的检查记录。
            </small>
          </p>
        </div>
      )}
      {!!others.length && (
        <details className="other-findings">
          <summary>
            其他已检查类别 <span>{others.length}</span>
            <Icon name="chevron" size={15} />
          </summary>
          <p className="muted">未标记不代表动作已确认正确。</p>
          {others.map(finding)}
        </details>
      )}
      {!!unchecked.length && (
        <div className="not-checked-finding" role="status">
          <strong>{unchecked.length} 个类别未检查</strong>
          <p>{unchecked.map((c) => zh(c.name)).join(' · ')}</p>
          <p>未检查的类别无法判断。你可以扩展复盘范围继续检查。</p>
        </div>
      )}
      {evidence && (
        <p className="evidence-note">
          <Icon name="check" size={14} /> 已核验记录来源 <span>·</span> 整段视频
        </p>
      )}
    </section>
  );
}
