import { zh } from './zh';
import { type RefObject, useEffect, useState } from 'react';
import Icon from './Icon';

export type ReferenceClip = {
  id: string;
  record_id: string;
  label_id: number;
  dataset_label: string;
  kind: 'normal_label' | 'error_label';
  view: string;
  frames: number;
  fps: number;
  duration_seconds: number;
};
export type ReferenceLookup = {
  status: string;
  items: ReferenceClip[];
  default_entry_id?: string | null;
  requested_label_ids?: number[];
  unavailable_label_ids?: number[];
  unavailable_entry_ids?: string[];
  notice?: string;
  dataset?: string;
  dataset_url?: string;
  repository_url?: string;
  dataset_revision?: string;
  license_note?: string;
};

export function ReferenceAnswer({
  data,
  onOpen,
  onRetry,
  names,
}: {
  data: ReferenceLookup | null;
  onOpen: () => void;
  onRetry: () => void;
  names: Record<string, string>;
}) {
  const missing = data?.unavailable_label_ids || [];
  return (
    <section className="assistant-answer" aria-label="参考视频搜索结果">
      <div className="answer-author">
        <Icon name="book" size={16} />
        <strong>复盘助手</strong>
      </div>
      <h3>对照研究样本</h3>
      {!data ? (
        <p>正在核对参考视频来源…</p>
      ) : data.status === 'load_error' ? (
        <>
          <p role="status">
            无法加载参考列表，请重试。
          </p>
          <button className="secondary" onClick={onRetry}>
            重新加载参考视频
          </button>
        </>
      ) : data.status !== 'available' ? (
        <p role="status">
          暂无经过核验的参考视频，已保存的结果不受影响。
        </p>
      ) : (
        <>
          <p>
            {data.items.some((item) => item.kind === 'normal_label') &&
            data.items.some((item) => item.kind === 'error_label')
              ? '可选择数据集标为“正确”的视频或错误示例，与自己的练习进行对照。'
              : data.items.some((item) => item.kind === 'normal_label')
                ? '有一段数据集标为“正确”的视频，可作一般参考。'
                : '有一段数据集标注的错误示例可供对照。'}
          </p>
          <button className="secondary" onClick={onOpen}>
            <Icon name="play" size={15} /> 并排播放
          </button>
          {!!missing.length && (
            <p className="reference-missing">
              暂无对应的专项参考视频：{' '}
              {missing.map((i) => names[i] || '所选类别').join('、')}。通用参考视频单独列出。
            </p>
          )}
          {!!data.unavailable_entry_ids?.length && (
            <p className="reference-missing">
              部分参考视频未能通过核验，已隐藏。
            </p>
          )}
        </>
      )}
      <p className="answer-limit">
        这些公开研究样本使用数据集原始标签，未经专业示范认证。查看参考视频不会重新评估你的动作或改变已有结果。
      </p>
    </section>
  );
}

export default function ReferenceComparison({
  data,
  runId,
  selectedId,
  onSelect,
  onClose,
  onPlayBoth,
  videoRef,
}: {
  data: ReferenceLookup;
  runId: string;
  selectedId: string;
  onSelect: (id: string) => void;
  onClose: () => void;
  onPlayBoth: () => void;
  videoRef: RefObject<HTMLVideoElement | null>;
}) {
  const [unavailable, setUnavailable] = useState(false);
  const selected = data.items.find((e) => e.id === selectedId);
  useEffect(() => setUnavailable(false), [runId, selectedId]);
  if (!selected) return null;
  return (
    <section className="reference-pane" aria-label="视频对照">
      <div className="comparison-pane-heading">
        <span>
          <Icon name="book" size={14} /> 数据集参考视频
        </span>
        <button className="icon-button" aria-label="关闭对照" onClick={onClose}>
          <Icon name="close" size={16} />
        </button>
      </div>
      <label className="sr-only" htmlFor="reference-choice">
        参考视频
      </label>
      <select id="reference-choice" value={selectedId} onChange={(e) => onSelect(e.target.value)}>
        {data.items.map((item) => (
          <option key={item.id} value={item.id}>
            {zh(item.dataset_label)} · {item.kind === 'normal_label' ? '正常示例' : '错误示例'}
          </option>
        ))}
      </select>
      <div className="video-frame reference-frame">
        <video
          ref={videoRef}
          key={`${runId}:${selectedId}`}
          controls
          muted
          playsInline
          preload="metadata"
          aria-label="数据集参考视频播放器"
          src={`/api/runs/${encodeURIComponent(runId)}/reference-clips/${encodeURIComponent(selectedId)}/media`}
          onError={() => setUnavailable(true)}
        />
      </div>
      {unavailable ? (
        <p className="reference-missing" role="status">
          无法播放或验证参考视频，请关闭对照后重新查找。
        </p>
      ) : (
        <>
          <p className="reference-label">
            数据集标注为“{zh(selected.dataset_label)}”
            {selected.kind === 'normal_label'
              ? '，仅供参考，未经专业示范认证。'
              : '，属于错误示例。'}
          </p>
          <button className="quiet play-comparison" onClick={onPlayBoth}>
            <Icon name="play" size={14} /> 同时从头播放
          </button>
          <p className="comparison-timing">
            两段视频均从头开始播放，动作时间点未对齐。
          </p>
        </>
      )}
      <details className="reference-source">
        <summary>
          来源与使用说明 <Icon name="chevron" size={12} />
        </summary>
        <p>
          {data.dataset} · {selected.record_id} · {selected.view} ·{' '}
          {selected.duration_seconds.toFixed(1)} 秒
        </p>
        <p>
          标签来自公开标注。完整视频由原始图像帧还原。
        </p>
        <a href={data.dataset_url} target="_blank" rel="noreferrer">
          数据集来源 ↗
        </a>
        <span> · </span>
        <a href={data.repository_url} target="_blank" rel="noreferrer">
          研究项目 ↗
        </a>
        <p>{zh(data.license_note || '')}</p>
      </details>
    </section>
  );
}
