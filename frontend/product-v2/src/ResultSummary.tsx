import { useState } from 'react';
import { reviewState, type FindingLike } from './reviewClient';

export default function ResultSummary({
  claims,
  assessment,
  targetStates,
  names,
}: {
  claims: FindingLike[];
  assessment?: { states: Record<string, string> } | null;
  targetStates: Record<string, string>;
  names: Record<string, string>;
}) {
  const [filter, setFilter] = useState<string | null>(null);
  const states = new Map(Object.entries(targetStates).map(([id, state]) => [Number(id), state]));
  for (const c of claims) states.set(c.label_id, reviewState(c, assessment));
  const groups = [
    { state: 'model_flagged', label: '已标记', style: 'flagged' },
    { state: 'uncertain', label: '待确认', style: 'uncertain' },
    { state: 'not_flagged', label: '已检查未标记', style: 'clear' },
    { state: 'not_evaluated', label: '未检查', style: 'unchecked' },
  ];
  const colors = ['#bd6c32', '#86719c', '#4e9281', '#abb7b7'];
  const counts = groups.map((g) => [...states.values()].filter((s) => s === g.state).length);
  let offset = 0;
  const segments = counts.flatMap((count, index) => {
    if (!count) return [];
    const start = offset;
    offset += (100 * count) / states.size;
    return [`${colors[index]} ${start}% ${offset}%`];
  });
  const checked = [...states.values()].filter((s) => s !== 'not_evaluated').length;
  return (
    <section className="result-summary" aria-label="检查范围概览">
      <div className="coverage-heading">
        <strong>
          已检查 {checked} / {states.size} 项
        </strong>
        <span>整段视频分析</span>
      </div>
      <div className="coverage-body">
        <div
          className="coverage-donut"
          aria-hidden="true"
          style={{
            background: segments.length
              ? `conic-gradient(from -90deg, ${segments.join(',')})`
              : '#e4e8e7',
          }}
        >
          <span>
            <strong>{states.size}</strong>
            <small>所选类别</small>
          </span>
        </div>
        <div className="finding-summary-grid">
          {groups.map((g, index) => (
            <button
              type="button"
              key={g.state}
              className={`summary-stat ${g.style}`}
              aria-pressed={filter === g.state}
              onClick={() => setFilter(filter === g.state ? null : g.state)}
            >
              <i style={{ background: colors[index] }} />
              <span>{g.label}</span>
              <b>{counts[index]}</b>
            </button>
          ))}
        </div>
      </div>
      {filter && (
        <p className="coverage-selection" role="status">
          <strong>{groups.find((g) => g.state === filter)?.label}：</strong>
          {[...states]
            .filter(([, state]) => state === filter)
            .map(([id]) => names[id] || `类别 ${id}`)
            .join(' · ') || '本组没有类别。'}
        </p>
      )}
      <p>点击上方分组，查看包含的检查类别。</p>
      {!![...states].filter(([, s]) => s === 'not_evaluated').length && (
        <details className="coverage-details">
          <summary>哪些类别未检查？</summary>
          <p>
            {[...states]
              .filter(([, s]) => s === 'not_evaluated')
              .map(([id]) => names[id] || `类别 ${id}`)
              .join(' · ')}
          </p>
        </details>
      )}
    </section>
  );
}
