import { useRef, useState } from 'react';
import guide from './practice-guide.json';
import './PracticeGuide.css';

const cards = Object.entries(guide.sections).map(([title, rows]) => ({
  title,
  items: Object.entries(rows).map(([q, a]) => ({ q, a })),
}));
cards.splice(1, 0, {
  title: '11 类动作',
  items: guide.labels.map(([id, zh, en, body]) => ({
    q: '#' + id + '  ' + zh + ' · ' + en,
    a: String(body),
  })),
});

export default function PracticeGuide() {
  const panel = useRef<HTMLDialogElement>(null);
  const [query, setQuery] = useState('');
  const [group, setGroup] = useState(0);
  const search = query.trim().toLowerCase();
  const filtered = cards
    .map(({ title, items }, i) => ({
      title,
      items: items.filter(({ q, a }) =>
        search ? (title + q + a).toLowerCase().includes(search) : i === group,
      ),
    }))
    .filter((g) => g.items.length);
  return (
    <>
      <button type="button" className="guide-link" onClick={() => panel.current?.showModal()}>
        使用指南
      </button>
      <dialog className="guide-sheet" ref={panel} aria-label="V17 使用指南">
        <header>
          <strong>使用指南与常见问题</strong>
          <button type="button" onClick={() => panel.current?.close()}>
            关闭
          </button>
        </header>
        <input
          type="search"
          aria-label="搜索使用指南"
          placeholder="搜索动作、操作或错误提示…"
          value={query}
          onChange={(e) => setQuery(e.currentTarget.value)}
        />
        <div className="guide-links">
          {cards.map(({ title }, i) => (
            <button
              key={title}
              type="button"
              aria-pressed={!search && group === i}
              onClick={() => {
                setQuery('');
                setGroup(i);
              }}
            >
              {title}
            </button>
          ))}
        </div>
        <div className="guide-body" key={search + '-' + group}>
          {!filtered.length && <p>未找到相关条目。试试“上传”“手臂”或在智能问答中描述具体问题。</p>}
          {filtered.map(({ title, items }) => (
            <section key={title}>
              <h3>{title}</h3>
              {title === '11 类动作' && (
                <p>
                  以下是 CPR-Coach
                  研究标签的回看提示。成人训练标准请看「成人训练标准」，勿将标签直接作为医学结论。
                </p>
              )}
              {items.map(({ q, a }) => (
                <details key={q} open={!!search && items.length === 1}>
                  <summary>{q}</summary>
                  <p>{a}</p>
                </details>
              ))}
            </section>
          ))}
          <section>
            <h3>资料来源</h3>
            {guide.sources.map(({ name, url }) => (
              <a key={url} href={url} target="_blank" rel="noopener noreferrer">
                {name} ↗
              </a>
            ))}
          </section>
        </div>
      </dialog>
    </>
  );
}
