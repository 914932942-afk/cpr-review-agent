import { useEffect, useState } from 'react';
import Icon from './Icon';
type StageTool = { request: { tool_id: string }; status: string; duration_ms: number | null };
const names: Record<string, string> = {
  'pose.extract': '正在读取视频',
  'skeleton.predict': '正在分析动作',
  'rgb.predict': '正在检查画面细节',
  'fusion.predict': '正在整理分析结果',
  'video.analyze': '正在分析本次练习',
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
      aria-label="分析进度"
      role="status"
      aria-live="polite"
    >
      <span className={stopped ? 'progress-symbol' : 'progress-symbol spinning'}>
        <Icon name={stopped ? 'info' : 'refresh'} />
      </span>
      <div>
        <strong>
          {status === 'cancelled'
            ? '已取消复盘'
            : stopped
              ? '本次复盘未完成'
              : reused
                ? '已载入保存的分析结果'
                : finishing
                  ? '正在核对依据并保存复盘记录'
                  : names[active?.request.tool_id || ''] || '正在准备分析视频'}
        </strong>
        <p>
          {stopped
            ? '你仍可查看已保存的复盘记录。'
            : reused
              ? '本次直接使用已保存的结果，无需重新分析视频。'
              : '分析可能需要几分钟。任务已保存在“我的练习”中。'}
        </p>
        {!!startedAt && !reused && (
          <div className="progress-time">
            已用时 {Math.floor(seconds / 60)}分 {String(seconds % 60).padStart(2, '0')}秒 ·{' '}
            {tools.filter((t) => t.status === 'succeeded').length} 个步骤已完成
          </div>
        )}
        {seconds >= 120 && !stopped && !reused && (
          <p className="progress-help">
            分析仍在进行，关闭或刷新页面不会取消任务。重新打开本次练习即可查看进度。
          </p>
        )}
        {!stopped && !reused && (
          <div className="progress-segments" aria-label="视频分析步骤">
            {toolIds.map((id) => (
              <span
                key={id}
                className={tools.find((t) => t.request.tool_id === id)?.status || 'waiting'}
                title={names[id] || '分析步骤'}
              />
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
