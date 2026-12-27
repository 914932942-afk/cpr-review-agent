import { useEffect, useRef, useState } from 'react';
import Icon from './Icon';
import './PracticeChat.css';

type Evidence = {
  id: number;
  zh: string;
  name: string;
  state: string;
  branch: number;
  threshold: number;
};
type Answer = {
  answer: string;
  model: string;
  report: string | null;
  elapsed_ms: number;
  evidence: Evidence[];
};
type Exchange = { question: string; response?: Answer; error?: string };
const states: Record<string, string> = {
  model_flagged: '已标记',
  uncertain: '待确认',
  not_flagged: '未标记',
  not_evaluated: '未检查',
};
const errors: Record<string, string> = {
  SOURCE_UNVERIFIED: '无法核验当前报告，请重新打开这次练习后再试。',
  OFFLINE: 'DeepSeek 暂不可用。仍可查看分析依据或使用复盘任务。',
  PROVIDER_UNAVAILABLE: 'DeepSeek 连接失败，请稍后重试。已保存的报告仍可查看。',
  ANSWER_UNVERIFIED: '本次回答未通过检查，请换一种问法或查看分析依据。',
  BUSY: '上一次提问仍在处理中，请稍后重试。',
};
// Never send arbitrary UI errors, filenames, notes, or traces to the provider.
function issueHint(message: string) {
  if (/50 MiB|文件过大/.test(message)) return 'size';
  if (/太短|至少 8 帧/.test(message)) return 'short';
  if (/1125|45 秒|太长/.test(message)) return 'long';
  if (/分辨率|像素/.test(message)) return 'resolution';
  if (/解码|完整视频/.test(message)) return 'decode';
  if (/格式|MP4/.test(message)) return 'format';
  if (/繁忙|稍后/.test(message)) return 'busy';
  if (/连接|网络/.test(message)) return 'connection';
  return 'unknown';
}
type Props = {
  screen: string;
  problem: string;
  action: { current: ((question: string) => void) | null };
  session: string | null;
  report: string | null;
  name?: string;
  active: boolean;
  disabled: boolean;
  onVerified: () => void;
};
export default function PracticeChat({
  screen,
  problem,
  action,
  session,
  report,
  name,
  active,
  disabled,
  onVerified,
}: Props) {
  const [thread, setThread] = useState(() => crypto.randomUUID());
  const [dialogue, setDialogue] = useState<Exchange[]>([]);
  const [draft, setDraft] = useState('');
  const [waiting, setWaiting] = useState(false);
  const controller = useRef<AbortController | null>(null);
  const view = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  useEffect(() => () => controller.current?.abort(), []);
  useEffect(() => {
    const box = view.current;
    if (active && box && dialogue.length) {
      const last = box.lastElementChild as HTMLElement | null;
      if (last) box.scrollTop = last.offsetTop - 10;
    }
  }, [active, dialogue]);
  const locked = disabled || waiting;
  useEffect(() => {
    action.current = (question) => {
      if (!locked) void send(question);
    };
    return () => {
      action.current = null;
    };
  });
  async function send(prompt: string) {
    const question = prompt.trim();
    if (locked || !question || controller.current) return;
    setWaiting(true);
    setDraft('');
    const req = new AbortController();
    controller.current = req;
    const timer = window.setTimeout(() => req.abort(), 45000);
    const prior = dialogue.slice(-19);
    setDialogue([...prior, { question }]);
    try {
      const r = await fetch('/api/review-chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: req.signal,
        body: JSON.stringify({
          question,
          session,
          report,
          thread,
          screen,
          issue: issueHint(problem),
        }),
      });
      const data = await r.json();
      if (!r.ok || data.report !== report || !data.answer) {
        setDialogue([
          ...prior,
          {
            question,
            error: errors[data.code] || '本次回答不可用，请核对当前练习后重试。',
          },
        ]);
      } else {
        setDialogue([...prior, { question, response: data }]);
        onVerified();
      }
    } catch {
      setDialogue([...prior, { question, error: '未收到 DeepSeek 回复，请检查网络后重试。' }]);
    } finally {
      window.clearTimeout(timer);
      controller.current = null;
      setWaiting(false);
    }
  }
  return (
    <div hidden={!active} className="practice-chat">
      <div className="pc-scope">
        <strong title={name}>{name || '使用帮助'}</strong>
        <span>{report ? '当前报告 · 整段录像' : '尚无复盘结果'}</span>
        {!!dialogue.length && (
          <button
            type="button"
            disabled={waiting}
            onClick={() => {
              setThread(crypto.randomUUID());
              setDialogue([]);
              setDraft('');
            }}
          >
            新对话
          </button>
        )}
      </div>
      <div className="pc-feed" ref={view} aria-live="polite" role="log" aria-label="智能问答记录">
        {!dialogue.length && (
          <div className="pc-intro">
            <strong>{report ? '想先了解哪一项？' : '需要帮助吗？'}</strong>
            <p>
              {report
                ? '我可以解释这份报告，帮你找到回看重点。提问不会重新分析视频或更改结果。'
                : '可以问我怎么使用系统、排查问题或理解动作。完成复盘后，还能结合你的报告继续提问。'}
            </p>
            {(report
              ? ['这次最值得回看什么？', '这 11 类分别是什么意思？', '怎样对比两次练习？']
              : problem
                ? ['刚才的提示怎么解决？', '上传文件有什么限制？']
                : ['怎么开始第一次复盘？', '能介绍一下 11 类动作吗？', '上传失败怎么排查？']
            ).map((x) => (
              <button
                key={x}
                type="button"
                disabled={locked}
                onClick={() => {
                  setDraft(x);
                  input.current?.focus();
                }}
              >
                {x}
              </button>
            ))}
          </div>
        )}
        {dialogue.map(({ question, response, error }, i) => (
          <div key={i} className="pc-entry">
            <p className="user-message">{question}</p>
            {response ? (
              <div className="pc-answer">
                <small>
                  DeepSeek · {response.model} · {(response.elapsed_ms / 1000).toFixed(1)} 秒
                </small>
                <p>{response.answer}</p>
                {response.evidence.map((e) => (
                  <div className="pc-proof" key={e.id}>
                    <strong>
                      {e.zh} · {states[e.state] || '未检查'}
                    </strong>
                    <span>
                      分支分数 {e.branch.toFixed(4)}　阈值 {e.threshold.toFixed(4)}
                    </span>
                  </div>
                ))}
                {!!response.evidence.length && (
                  <small>来自当前报告 · 分支分数不代表动作出错概率</small>
                )}
              </div>
            ) : error ? (
              <div className="pc-error" role="alert">
                {error}{' '}
                <button type="button" disabled={locked} onClick={() => void send(question)}>
                  重试
                </button>
              </div>
            ) : (
              <p role="status">正在等待 DeepSeek 回复…</p>
            )}
          </div>
        ))}
      </div>
      <form
        className="message-composer"
        aria-label="向 DeepSeek 提问"
        onSubmit={(e) => {
          e.preventDefault();
          void send(draft);
        }}
      >
        <textarea
          id="request-text"
          aria-label="你的问题"
          ref={input}
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          rows={2}
          maxLength={2000}
          disabled={locked}
          placeholder={report ? '针对这份复盘提问，支持中英文…' : '想了解哪个操作？'}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              e.currentTarget.form?.requestSubmit();
            }
          }}
        />
        <div className="composer-bottom">
          <span>Enter 发送 · Shift + Enter 换行</span>
          <button
            className="send-message"
            type="submit"
            disabled={locked || !draft.trim()}
            aria-label="发送消息"
          >
            <Icon name="arrow" size={19} />
          </button>
        </div>
      </form>
      <p className="composer-note">
        DeepSeek 接收问题、近期对话、页面状态与相关指标，不上传录像。仅供训练参考。
      </p>
    </div>
  );
}
