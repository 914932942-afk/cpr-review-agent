export default function FocusPicker({
  labels,
  names,
  selected,
  disabled,
  onChange,
}: {
  labels: number[];
  names: Record<string, string>;
  selected: number[];
  disabled: boolean;
  onChange: (ids: number[]) => void;
}) {
  return (
    <div className="focus-picker" role="group" aria-label="关注范围">
      <div className="focus-picker-heading">
        <strong>这次想复盘什么？</strong>
        <span>已选 {selected.length} 项</span>
      </div>
      <p className="muted">选择要查看的类别，结果针对整段视频。</p>
      <div className="focus-options">
        {labels.map((id) => (
          <button
            key={id}
            type="button"
            aria-pressed={selected.includes(id)}
            disabled={disabled}
            onClick={() =>
              onChange(
                selected.includes(id)
                  ? selected.filter((i) => i !== id)
                  : [...selected, id].sort((a, b) => a - b),
              )
            }
          >
            <span className="choice-mark" aria-hidden="true">
              {selected.includes(id) ? '✓' : ''}
            </span>
            {names[id] || '类别'}
          </button>
        ))}
      </div>
      <div className="focus-utilities">
        <button type="button" disabled={disabled} onClick={() => onChange(labels)}>
          全选
        </button>
        <button type="button" disabled={disabled || !selected.length} onClick={() => onChange([])}>
          清空
        </button>
      </div>
    </div>
  );
}
