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
  const states = new Map(Object.entries(targetStates).map(([id, state]) => [Number(id), state]));
  for (const c of claims) states.set(c.label_id, reviewState(c, assessment));
  const groups = [
    { state: 'model_flagged', label: 'Flagged for review', style: 'flagged' },
    { state: 'uncertain', label: 'Needs another look', style: 'uncertain' },
    { state: 'not_flagged', label: 'Checked, not flagged', style: 'clear' },
    { state: 'not_evaluated', label: 'Not checked', style: 'unchecked' },
  ];
  const checked = [...states.values()].filter((s) => s !== 'not_evaluated').length;
  return (
    <section className="result-summary" aria-label="Review coverage summary">
      <div className="coverage-heading">
        <strong>
          {checked} of {states.size} requested categories checked
        </strong>
        <span>Whole-clip review</span>
      </div>
      <div className="finding-summary-grid">
        {groups.map((g) => (
          <div key={g.state} className={`summary-stat ${g.style}`}>
            <b>{[...states.values()].filter((s) => s === g.state).length}</b>
            <span>{g.label}</span>
          </div>
        ))}
      </div>
      <p>
        Uncertain results are kept separate from supported findings. Not flagged does not establish
        correct technique.
      </p>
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
