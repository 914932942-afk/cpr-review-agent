import { useEffect, useState } from 'react';
import Icon from './Icon';
type StageTool = { request: { tool_id: string }; status: string; duration_ms: number | null };
const names: Record<string, string> = {
  'pose.extract': 'Reading your video',
  'skeleton.predict': 'Reviewing movement',
  'rgb.predict': 'Looking at visual details',
  'fusion.predict': 'Preparing your findings',
  'video.analyze': 'Reviewing your practice',
};
export default function AnalysisProgress({
  status,
  tools,
  toolIds,
  reused,
  startedAt,
}: {
  status: string;
  tools: StageTool[];
  toolIds: string[];
  reused: boolean;
  startedAt?: number;
}) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, []);
  const seconds = startedAt ? Math.max(0, Math.floor(now / 1000 - startedAt)) : 0;
  const finishing = tools.length > 0 && tools.every((t) => t.status === 'succeeded');
  const active = tools.find((t) => t.status === 'running' || t.status === 'queued');
  const stopped = ['failed', 'rejected', 'cancelled'].includes(status);
  return (
    <section
      className={`analysis-progress ${stopped ? 'stopped' : ''}`}
      aria-label="Analysis progress"
      role="status"
      aria-live="polite"
    >
      <span className={stopped ? 'progress-symbol' : 'progress-symbol spinning'}>
        <Icon name={stopped ? 'info' : 'refresh'} />
      </span>
      <div>
        <strong>
          {status === 'cancelled'
            ? 'Review cancelled'
            : stopped
              ? 'This review could not be completed'
              : reused
                ? 'Your saved analysis is ready'
                : finishing
                  ? 'Checking evidence and saving your review'
                  : names[active?.request.tool_id || ''] || 'Preparing your video review'}
        </strong>
        <p>
          {stopped
            ? 'Your saved reviews are still available.'
            : reused
              ? 'Your video did not need to be analysed again.'
              : 'This may take a few minutes. The submitted task is saved in Your practices.'}
        </p>
        {!!startedAt && !reused && (
          <div className="progress-time">
            Elapsed {Math.floor(seconds / 60)}m {String(seconds % 60).padStart(2, '0')}s ·{' '}
            {tools.filter((t) => t.status === 'succeeded').length} stages completed
          </div>
        )}
        {seconds >= 120 && !stopped && !reused && (
          <p className="progress-help">
            The review is still active. Closing or refreshing this page does not cancel it; reopen
            this practice to check progress.
          </p>
        )}
        {!stopped && !reused && (
          <div className="progress-segments" aria-label="Video review stages">
            {toolIds.map((id) => (
              <span
                key={id}
                className={tools.find((t) => t.request.tool_id === id)?.status || 'waiting'}
                title={names[id] || 'Review stage'}
              />
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
