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
    { state: 'model_flagged', label: 'Flagged for review', style: 'flagged' },
    { state: 'uncertain', label: 'Needs another look', style: 'uncertain' },
    { state: 'not_flagged', label: 'Checked, not flagged', style: 'clear' },
    { state: 'not_evaluated', label: 'Not checked', style: 'unchecked' },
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
    <section className="result-summary" aria-label="Review coverage summary">
      <div className="coverage-heading">
        <strong>
          {checked} of {states.size} requested categories checked
        </strong>
        <span>Whole-clip review</span>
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
            <small>requested</small>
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
          <strong>{groups.find((g) => g.state === filter)?.label}: </strong>
          {[...states]
            .filter(([, state]) => state === filter)
            .map(([id]) => names[id] || `Category ${id}`)
            .join(' · ') || 'No categories in this group.'}
        </p>
      )}
      <p>Select a category group to see which checks it contains.</p>
      {!![...states].filter(([, s]) => s === 'not_evaluated').length && (
        <details className="coverage-details">
          <summary>Which categories were not checked?</summary>
          <p>
            {[...states]
              .filter(([, s]) => s === 'not_evaluated')
              .map(([id]) => names[id] || `Category ${id}`)
              .join(' · ')}
          </p>
        </details>
      )}
    </section>
  );
}
