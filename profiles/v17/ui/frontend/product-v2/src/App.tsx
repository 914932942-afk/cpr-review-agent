import PracticeGuide from './PracticeGuide';
import PracticeChat from './PracticeChat';
import { zh, localLabels, moduleName, practiceName } from './zh';
import { useEffect, useRef, useState } from 'react';
import { flushSync } from 'react-dom';
import AnalysisProgress from './AnalysisProgress';
import ContextPanel, { type BoundContext } from './ContextPanel';
import EvidencePanel from './EvidencePanel';
import GroundedReview from './GroundedReview';
import HistoryPanel, { type Workspace } from './HistoryPanel';
import ReviewConversation from './ReviewConversation';
import FocusPicker from './FocusPicker';
import Icon from './Icon';
import ResultSummary from './ResultSummary';
import {
  api,
  ApiError,
  friendlyError,
  restoredWorkspace,
  restoredRun,
  readStored,
  store,
  uploadVideo,
  reviewState,
  readPendingReview,
  PENDING_KEY,
  withSubmissionLock,
  type PendingReview,
  type UploadState,
} from './reviewClient';
import './product-v2.css';
import ReportExport from './ReportExport';
import ReferenceComparison, { ReferenceAnswer, type ReferenceLookup } from './ReferenceComparison';
import PracticeContinuityPanel, { type ContinuityState } from './PracticeContinuity';
import ReviewComparison from './ReviewComparison';
import NotebookPanel from './NotebookPanel';

type Goal = {
  intent: string;
  target_label_ids?: number[];
  analysis_mode?: string;
  allow_partial?: boolean;
  analysis_budget_seconds?: number;
  output_options?: { example_scope: 'general' | 'category' };
  memory_commands?: { operation: string; label_ids?: number[] }[];
};
type Response = {
  title: string;
  message: string;
  workflow_reached_end: boolean;
  analysis_status: string;
  target_states: Record<string, string>;
  classification_claims: {
    label_id: number;
    name: string;
    state: string;
    uncalibrated_score: number;
  }[];
  reused_result?: boolean;
  module_assessment?: {
    calibration_status: string;
    calibration_profile: string;
    states: Record<string, string>;
    calibrated_probabilities?: Record<string, number>;
  } | null;
  prediction?: {
    clip_id: string;
    asset_id: string;
    decoded_frames: number;
    reported_fps: number;
    video_sha256: string;
    bundle_sha256: string;
    analysis_seconds: number;
    evidence_scope: string;
    analysis_route?: 'full-v15' | 'body-qualified-v1';
    supported_label_ids?: number[];
  } | null;
  scheduling?: { partial_scope_authorised?: boolean };
  visual_processing?: {
    mode: 'lightweight' | 'full_visual';
    sampled_frames: number;
    requested_frames: number;
    scope_unchanged: boolean;
  } | null;
  memory_receipts: unknown[];
  limitations: string[];
};
type Run = {
  id: string;
  session_id: string;
  status: string;
  revision: number;
  created_at?: number;
  trace_id: string;
  error_code: string | null;
  report_id: string | null;
  response: Response | null;
  reference_requested?: boolean;
  resume_payload: unknown;
  cancel_requested: boolean;
  review_context?: {
    source_report_id: string | null;
    snapshot_id: string;
    target_label_ids: number[];
  };
  wait: null | {
    kind: string;
    context_code?: string;
    wait_id: string;
    interrupt_id?: string;
    question?: string;
    context_snapshot_id?: string;
    source_confirmation_required?: boolean;
    scope_confirmation_required?: boolean;
    bound_video_name?: string;
    bound_source_report_id?: string | null;
  };
};
type Event = {
  seq: number;
  node_id: string | null;
  kind: string;
  payload: Record<string, unknown>;
  created_at: number;
};
type Tool = {
  id: string;
  status: string;
  duration_ms: number | null;
  request: { tool_id: string };
  output: null | { is_stub: boolean };
};
type GatewayStatus = {
  mode: 'disabled' | 'deepseek';
  network_enabled: boolean;
  key_configured: boolean;
  connection_verified: boolean;
  model?: string;
};
type Capabilities = {
  tools?: string[];
  reference_tools?: string[];
  upload_preflight?: boolean;
  review_workspace_tools?: boolean;
  practice_continuity?: boolean;
  context_binding?: string;
  vision_pipeline?: string;
  module_status?: Record<string, string>;
  module_slots?: Record<string, { implementation_id: string; kind: string }>;
  llm: GatewayStatus;
  mode: string;
  nodes: Record<string, string>;
  candidate_labels: number[];
  label_names: Record<string, string>;
};
const terminal = new Set(['completed', 'partially_completed', 'rejected', 'failed', 'cancelled']);
const retryableFailureCodes = new Set([
  'VISION_TIMEOUT',
  'VISION_PROCESS_FAILED',
  'VISION_TOOL_ERROR',
  'INVALID_VISION_OUTPUT',
  'SERVICE_TIMEOUT',
  'CLOSING_TIMEOUT',
  'NODE_ERROR',
  'BRANCH_STAGE_FAILED',
]);

export default function App() {
  const [workspace, setWorkspace] = useState<Workspace | null>(() => restoredWorkspace());
  const [runId, setRunId] = useState<string | null>(() =>
    restoredWorkspace() ? restoredRun() : null,
  );
  const [run, setRun] = useState<Run | null>(null);
  const [events, setEvents] = useState<Event[]>([]),
    [tools, setTools] = useState<Tool[]>([]);
  const [caps, setCaps] = useState<Capabilities | null>(null),
    [health, setHealth] = useState(false);
  const [preferences, setPreferences] = useState<{ label_ids: number[] }[]>([]);
  const [targets, setTargets] = useState<number[]>([4, 5]);
  const [reviewBudget, setReviewBudget] = useState(900);
  const [allowPartial, setAllowPartial] = useState(false);
  const [intent, setIntent] = useState('analyse');
  const [text, setText] = useState('');
  const [error, setError] = useState(''),
    [pending, setPending] = useState(false);
  const [boundContext, setBoundContext] = useState<BoundContext | null>(null);
  const [contextError, setContextError] = useState('');
  const [contextRevision, setContextRevision] = useState(0);
  const [sourceConfirmed, setSourceConfirmed] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const practiceVideo = useRef<HTMLVideoElement>(null);
  const referenceVideo = useRef<HTMLVideoElement>(null);
  const [referenceResult, setReferenceResult] = useState<{
    run_id: string;
    session_id: string;
    source_report_id: string | null;
    data: ReferenceLookup;
  } | null>(null);
  const [referenceRetry, setReferenceRetry] = useState(0);
  const [selectedReference, setSelectedReference] = useState<string | null>(null);
  const [continuity, setContinuity] = useState<ContinuityState | null>(null);
  const [continuityError, setContinuityError] = useState('');
  const [continuityRefresh, setContinuityRefresh] = useState(0);
  const [startingFocusRevision, setStartingFocusRevision] = useState(0);
  const continuityHydrated = useRef('');
  const focusWrite = useRef<{ signature: string; key: string } | null>(null);
  const currentSession = useRef(workspace?.session_id);
  currentSession.current = workspace?.session_id;
  const clarificationScopeGuard = useRef(false);
  const restoredScope = useRef('');
  const supportDialog = useRef<HTMLDialogElement>(null);
  const sidebarElement = useRef<HTMLElement>(null);
  const [assistantOpen, setAssistantOpen] = useState(() => {
    try {
      return window.innerWidth > 760 && sessionStorage.getItem('cpr.assistantExpanded') === 'true';
    } catch {
      return false;
    }
  });
  const [assistantDocked, setAssistantDocked] = useState(false);
  const questionAction = useRef<((question: string) => void) | null>(null);
  const [taskMode,setTaskMode]=useState(false);
  const assistantTrigger = useRef<HTMLButtonElement>(null);
  const [noteSuggestion, setNoteSuggestion] = useState<{
    session: string;
    report: string;
    ids: number[];
  } | null>(null);
  const [uploadIssue, setUploadIssue] = useState('');
  const assistantElement = useRef<HTMLElement>(null);
  const [mobileNav, setMobileNav] = useState(() => window.matchMedia('(max-width: 760px)').matches);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [focusOpen, setFocusOpen] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [fileCheck, setFileCheck] = useState<{
    asset_id: string;
    duration_seconds: number;
    decoded_frames: number;
    dimensions_hw: number[];
  } | null>(null);
  const [dragging, setDragging] = useState(false);
  const [lastMessage, setLastMessage] = useState('');
  const [savedReport, setSavedReport] = useState<{
    id: string;
    session_id: string;
    run_id: string;
    response: Response;
  } | null>(null);
  const [queuedWrite, setQueuedWrite] = useState<PendingReview | null>(() => readPendingReview());
  const queuedWriteRef = useRef(queuedWrite);
  const [connectionIssue, setConnectionIssue] = useState(false);
  const [readInterrupted, setReadInterrupted] = useState(false);
  const [lastReadAt, setLastReadAt] = useState<number | null>(null);
  const [connectionRevision, setConnectionRevision] = useState(0);
  const [pollRevision, setPollRevision] = useState(0);
  const [storageNotice, setStorageNotice] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<UploadState | null>(null);
  const [mediaError, setMediaError] = useState(false);
  const [mediaRevision, setMediaRevision] = useState(0);
  const [draftSession, setDraftSession] = useState<string | null>(null);
  const capsReady = useRef(false);
  const checkConnection = useRef<() => void>(() => {});
  const real = caps?.mode === 'experimental';
  const llmEnabled = caps?.llm?.mode === 'deepseek';
  const busy = !!runId && (!run || !terminal.has(run.status));
  const sessionCompatible = workspace?.bundle_compatible !== false;
  const bound = caps?.context_binding === 'bound-v1';
  const activeRun = run?.session_id === workspace?.session_id ? run : null;
  const viewedReportId = activeRun?.response?.prediction
    ? activeRun.report_id
    : activeRun?.review_context?.source_report_id || workspace?.source_report_id;
  const contextReady =
    !bound ||
    (boundContext?.session_id === workspace?.session_id &&
      !contextError &&
      (!viewedReportId || boundContext?.source?.report_id === viewedReportId));
  const canReview = !!caps && health && !!workspace?.asset_id && sessionCompatible && contextReady;
  useEffect(() => {
    let disposed = false;
    setFileCheck(null);
    if (workspace?.asset_id) {
      const assetId = workspace.asset_id;
      api<{
        inspection?: {
          status: string;
          duration_seconds: number;
          decoded_frames: number;
          dimensions_hw: number[];
        };
      }>(`/assets/${encodeURIComponent(assetId)}`)
        .then((asset) => {
          if (!disposed && asset.inspection?.status === 'passed')
            setFileCheck({ asset_id: assetId, ...asset.inspection });
        })
        .catch(() => {});
    }
    return () => {
      disposed = true;
    };
  }, [workspace?.asset_id, connectionRevision]);
  const scopeLocked = pending || !!queuedWrite || (busy && run?.status !== 'waiting_user');
  const seen = new Set(events.filter((e) => e.kind === 'node.enter').map((e) => e.node_id));
  const current = [...events].reverse().find((e) => e.kind === 'node.enter')?.node_id;

  useEffect(() => {
    if (!caps || !activeRun?.response?.classification_claims.length || !activeRun.report_id) return;
    const key = `${activeRun.session_id}:${activeRun.id}`;
    if (restoredScope.current === key) return;
    restoredScope.current = key;
    setTargets(activeRun.response.classification_claims.map((c) => c.label_id));
  }, [activeRun?.report_id, caps, activeRun?.session_id]);

  useEffect(() => {
    const sid = workspace?.session_id;
    if (!bound || !sid) {
      setBoundContext(null);
      return;
    }
    let disposed = false;
    setBoundContext(null);
    setContextError('');
    const query = viewedReportId ? `?source_report_id=${encodeURIComponent(viewedReportId)}` : '';
    api<BoundContext>(`/sessions/${encodeURIComponent(sid)}/context${query}`)
      .then((value) => {
        if (!disposed) setBoundContext(value);
      })
      .catch((e) => {
        if (!disposed) setContextError(e.message);
      });
    return () => {
      disposed = true;
    };
  }, [
    bound,
    workspace?.session_id,
    viewedReportId,
    run?.status,
    startingFocusRevision,
    connectionRevision,
    contextRevision,
  ]);

  useEffect(() => {
    const sid = workspace?.session_id;
    let disposed = false;
    setContinuity(null);
    setContinuityError('');
    if (sid && caps?.practice_continuity) {
      api<ContinuityState>(`/sessions/${encodeURIComponent(sid)}/continuity`)
        .then((value) => {
          if (disposed) return;
          setContinuity(value);
          if (!value.locked && continuityHydrated.current !== sid)
            setTargets(
              value.selection.status === 'available'
                ? value.selection.label_ids
                : caps.candidate_labels,
            );
          continuityHydrated.current = sid;
        })
        .catch(() => {
          if (!disposed)
            setContinuityError(
              '暂时无法读取以往练习，仍可复盘当前视频。',
            );
        });
    }
    return () => {
      disposed = true;
    };
  }, [workspace?.session_id, caps, continuityRefresh, run?.status]);

  async function usePreviousFocus(
    reportId: string | null,
    revision: number,
    notebook?: { sessionId: string; revision: number },
  ) {
    const sid = workspace?.session_id;
    if (!sid) return;
    const body = {
      source_report_id: reportId,
      revision,
      ...(notebook
        ? {
            source_notebook_session_id: notebook.sessionId,
            source_notebook_revision: notebook.revision,
          }
        : {}),
    };
    const signature = JSON.stringify([sid, body]);
    if (focusWrite.current?.signature !== signature)
      focusWrite.current = { signature, key: crypto.randomUUID() };
    let saved;
    try {
      saved = await api<{ label_ids: number[] }>(
        `/sessions/${encodeURIComponent(sid)}/continuity`,
        'POST',
        body,
        focusWrite.current.key,
      );
    } catch (e) {
      if (currentSession.current === sid && e instanceof ApiError && e.status === 409) {
        continuityHydrated.current = '';
        setContinuityRefresh((n) => n + 1);
      }
      throw e;
    }
    if (currentSession.current !== sid) return;
    focusWrite.current = null;
    setTargets(saved.label_ids.length ? saved.label_ids : caps?.candidate_labels || []);
    setContinuityRefresh((n) => n + 1);
    setStartingFocusRevision((v) => v + 1);
  }

  useEffect(() => {
    if (!viewedReportId) return;
    setWorkspace((ws) =>
      ws && ws.source_report_id !== viewedReportId
        ? { ...ws, source_report_id: viewedReportId }
        : ws,
    );
  }, [viewedReportId]);

  useEffect(() => {
    setSourceConfirmed(false);
    if (run?.wait) setIntent(run.wait.bound_source_report_id ? 'explain' : 'analyse');
    if (run?.wait?.scope_confirmation_required) {
      clarificationScopeGuard.current = true;
      setTargets([]);
    }
  }, [run?.wait?.wait_id]);

  useEffect(() => {
    let disposed = false;
    api<{ label_ids: number[] }[]>('/preferences')
      .then((value) => {
        if (!disposed) setPreferences(value);
      })
      .catch(() => {});
    return () => {
      disposed = true;
    };
  }, [connectionRevision]);
  useEffect(() => {
    if (!store('cpr.workspace', workspace)) setStorageNotice(true);
  }, [workspace]);
  useEffect(() => {
    if (!store('cpr.runId', runId)) setStorageNotice(true);
    if (!runId) {
      setRun(null);
      setEvents([]);
      setTools([]);
      setReadInterrupted(false);
      return;
    }
    let disposed = false,
      timer: number,
      cursor = 0,
      failures = 0;
    async function poll() {
      let delay = 1200;
      try {
        const [next, log, executions] = await Promise.all([
          api<Run>(`/runs/${runId}`),
          api<{ events: Event[] }>(`/runs/${runId}/events?after_seq=${cursor}`),
          api<Tool[]>(`/runs/${runId}/tools`),
        ]);
        if (disposed) return;
        if (next.session_id !== currentSession.current) {
          setError(
            '这条请求属于其他练习，请在“我的练习”中打开对应记录。',
          );
          setRun(null);
          setEvents([]);
          setTools([]);
          setRunId(null);
          return;
        }
        failures = 0;
        setReadInterrupted(false);
        setLastReadAt(Date.now());
        setRun(next);
        setTools(executions);
        cursor = Math.max(cursor, ...log.events.map((e) => e.seq));
        setEvents((previous) => {
          const merged = new Map(previous.map((e) => [e.seq, e]));
          log.events.forEach((e) => merged.set(e.seq, e));
          return [...merged.values()].sort((a, b) => a.seq - b.seq);
        });
        if (terminal.has(next.status)) {
          api<{ label_ids: number[] }[]>('/preferences')
            .then((x) => {
              if (!disposed) setPreferences(x);
            })
            .catch(() => {});
          return;
        }
        delay = next.status === 'waiting_user' ? 2000 : 1200;
      } catch (e) {
        if (disposed) return;
        if (e instanceof ApiError && (e.status === 404 || e.status === 410)) {
          setError(
            '找不到这条请求，请从历史记录中选择练习。',
          );
          setRunId(null);
          return;
        }
        setReadInterrupted(true);
        failures += 1;
        delay = Math.min(8000, 1000 * 2 ** Math.min(failures, 3));
      }
      if (!disposed) timer = window.setTimeout(poll, delay);
    }
    void poll();
    return () => {
      disposed = true;
      window.clearTimeout(timer);
    };
  }, [runId, pollRevision, connectionRevision]);

  useEffect(() => {
    let disposed = false,
      checking = false,
      ready = false,
      generation = 0;
    async function check(force = false) {
      if (checking) return;
      checking = true;
      const started = generation;
      try {
        const h = await api<{ status: string; llm_details?:GatewayStatus }>('/health');
        if (disposed || started !== generation) return;
        if (h.status !== 'ok') throw Error('服务暂不可用');
        if (!ready || force) {
          const value = await api<Capabilities>('/capabilities');
          if (disposed || started !== generation) return;
          setCaps({ ...value, label_names: localLabels(value.label_names || {}) });
          if (
            !capsReady.current &&
            value.mode === 'experimental' &&
            !clarificationScopeGuard.current
          )
            setTargets(value.candidate_labels);
          capsReady.current = true;
          setConnectionRevision((v) => v + 1);
        }
        if (h.llm_details) setCaps(c=>c && c.llm.connection_verified!==h.llm_details!.connection_verified?{...c,llm:h.llm_details!}:c);
        ready = true;
        setHealth(true);
        setConnectionIssue(false);
      } catch {
        if (!disposed && started === generation) {
          ready = false;
          setHealth(false);
          setConnectionIssue(true);
        }
      } finally {
        checking = false;
      }
    }
    const offline = () => {
      generation += 1;
      ready = false;
      setHealth(false);
      setConnectionIssue(true);
    };
    const online = () => void check(true);
    checkConnection.current = online;
    const visible = () => {
      if (document.visibilityState === 'visible') void check();
    };
    void check();
    const timer = window.setInterval(() => void check(), 10000);
    window.addEventListener('online', online);
    window.addEventListener('offline', offline);
    document.addEventListener('visibilitychange', visible);
    return () => {
      disposed = true;
      window.clearInterval(timer);
      window.removeEventListener('online', online);
      window.removeEventListener('offline', offline);
      document.removeEventListener('visibilitychange', visible);
    };
  }, []);
  useEffect(() => {
    setMediaError(false);
    setMediaRevision(0);
  }, [workspace?.asset_id]);
  useEffect(() => {
    const sid = workspace?.session_id || null;
    setAllowPartial(false);
    setReviewBudget(900);
    const draft = sid ? readStored<unknown>(`cpr.messageDraft.${sid}`) : null;
    setText(typeof draft === 'string' ? draft.slice(0, 2000) : '');
    setDraftSession(sid);
  }, [workspace?.session_id]);
  useEffect(() => {
    const sid = workspace?.session_id;
    if (sid && draftSession === sid && !store(`cpr.messageDraft.${sid}`, text || null))
      setStorageNotice(true);
  }, [text, draftSession, workspace?.session_id]);

  useEffect(() => {
    const changed = (event: StorageEvent) => {
      if (event.key !== PENDING_KEY) return;
      const value = readPendingReview();
      queuedWriteRef.current = value;
      setQueuedWrite(value);
    };
    window.addEventListener('storage', changed);
    return () => window.removeEventListener('storage', changed);
  }, []);

  function rememberWrite(value: PendingReview | null) {
    queuedWriteRef.current = value;
    setQueuedWrite(value);
    if (!store(PENDING_KEY, value)) setStorageNotice(true);
  }
  async function submitReview(
    path: string,
    body: Record<string, unknown>,
    submissionWorkspace: Workspace | null = workspace,
  ) {
    if (!submissionWorkspace) throw new Error('请先打开一次练习。');
    return withSubmissionLock(async () => {
      const existing = queuedWriteRef.current || readPendingReview();
      if (existing) {
        rememberWrite(existing);
        throw new Error('请先恢复上次未确认的请求，再提交新请求。');
      }
      const operation: PendingReview = {
        version: 1,
        path,
        body,
        key: crypto.randomUUID(),
        workspace: submissionWorkspace,
        createdAt: Date.now(),
      };
      rememberWrite(operation);
      try {
        const value = await api<{ run_id: string }>(path, 'POST', body, operation.key);
        rememberWrite(null);
        return value;
      } catch (error) {
        if (error instanceof ApiError && !error.transport && error.status < 500)
          rememberWrite(null);
        throw error;
      }
    });
  }
  async function recoverReview() {
    return withSubmissionLock(async () => {
      const operation = queuedWriteRef.current;
      if (!operation) return;
      try {
        const value = await api<{ run_id: string }>(
          operation.path,
          'POST',
          operation.body,
          operation.key,
        );
        rememberWrite(null);
        setWorkspace(operation.workspace);
        setRun(null);
        setEvents([]);
        setTools([]);
        setRunId(value.run_id);
        setPollRevision((v) => v + 1);
        setLastMessage('已恢复上次复盘请求');
        if (typeof operation.body.message === 'string' && operation.body.message) {
          store(`cpr.messageDraft.${operation.workspace.session_id}`, null);
          if (workspace?.session_id === operation.workspace.session_id) setText('');
        }
      } catch (error) {
        if (error instanceof ApiError && !error.transport && error.status < 500)
          rememberWrite(null);
        throw error;
      }
    });
  }

  async function perform(action: () => Promise<void>) {
    setPending(true);
    setError('');
    try {
      await action();
    } catch (e) {
      if (!queuedWriteRef.current) setError((e as Error).message);
    } finally {
      setPending(false);
    }
  }
  async function demo() {
    const value = await api<{
      session: { id: string };
      asset: { id: string; name: string };
      clip: { id: string };
    }>('/demo/session', 'POST');
    const ws = {
      session_id: value.session.id,
      asset_id: value.asset.id,
      clip_id: value.clip.id,
      name: value.asset.name,
    };
    setWorkspace(ws);
    setRunId(null);
    setRun(null);
    setEvents([]);
    setTools([]);
    return ws;
  }
  async function send(goal?: Goal, message = '', reference?: { scope: string; source: string }) {
    if (real && !workspace?.asset_id)
      throw new Error('请先上传练习视频或打开已保存的复盘记录。');
    const ws: Workspace = workspace || (await demo());
    if (ws.bundle_compatible === false)
      throw new Error('模型版本已更新，请新建练习。');
    const value = await submitReview(
      `/sessions/${ws.session_id}/turns`,
      {
        message,
        ...(goal ? { goal } : {}),
        ...(bound
          ? {
              context: {
                source_report_id: viewedReportId || boundContext?.source?.report_id || null,
                reference: reference || {
                  scope: 'explicit',
                  source: viewedReportId ? 'viewed_report' : 'current_clip',
                },
              },
            }
          : {}),
      },
      ws,
    );
    setRun(null);
    setEvents([]);
    setTools([]);
    setRunId(value.run_id);
  }
  async function upload(file: File) {
    const asset = await uploadVideo<{ id: string; name: string }>(file, setUploadProgress);
    const clip = await api<{ id: string }>('/clips', 'POST', { asset_id: asset.id });
    const session = await api<{ id: string }>('/sessions', 'POST', { clip_id: clip.id });
    setTargets(caps?.candidate_labels || []);
    setWorkspace({
      session_id: session.id,
      clip_id: clip.id,
      asset_id: asset.id,
      name: asset.name,
    });
    setRunId(null);
    setRun(null);
    setEvents([]);
    setTools([]);
  }
  async function continueForm() {
    if (!run?.wait?.interrupt_id) throw new Error('正在等待保存进度');
    await submitReview(`/runs/${run.id}/resume`, {
      kind: 'user_answer',
      wait_id: run.wait.wait_id,
      interrupt_id: run.wait.interrupt_id,
      revision: run.revision,
      goal: {
        intent,
        analysis_mode: intent === 'analyse' ? 'adaptive' : 'existing_only',
        target_label_ids: targets,
        allow_partial: allowPartial,
        analysis_budget_seconds: reviewBudget,
      },
      ...(run.wait.context_snapshot_id
        ? {
            context_confirmation: {
              snapshot_id: run.wait.context_snapshot_id,
              use_bound_source: true,
            },
          }
        : {}),
    });
  }
  const nodeList = Object.entries(caps?.nodes || {});
  const displayedReportId =
    (activeRun?.response?.prediction ? activeRun.report_id : viewedReportId) || null;
  useEffect(() => {
    let disposed = false;
    setSavedReport(null);
    if (displayedReportId)
      api<{ id: string; session_id: string; run_id: string; response: Response }>(
        `/reports/${encodeURIComponent(displayedReportId)}`,
      )
        .then((value) => {
          if (!disposed) setSavedReport(value);
        })
        .catch(() => {
          if (!disposed) setSavedReport(null);
        });
    return () => {
      disposed = true;
    };
  }, [displayedReportId, workspace?.session_id, connectionRevision]);
  useEffect(() => {
    if (activeRun?.wait?.wait_id) setFocusOpen(false);
  }, [activeRun?.wait?.wait_id]);
  useEffect(() => {
    const query = window.matchMedia('(max-width: 760px)');
    const change = () => {
      setMobileNav(query.matches);
      if (!query.matches) setSidebarOpen(false);
    };
    query.addEventListener('change', change);
    return () => query.removeEventListener('change', change);
  }, []);
  useEffect(() => {
    if (!sidebarOpen || !mobileNav) return;
    const previous = document.activeElement as HTMLElement | null;
    const overflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    const focusables = () =>
      Array.from(
        sidebarElement.current?.querySelectorAll<HTMLElement>(
          'button:not(:disabled), summary, a[href]',
        ) || [],
      ).filter((el) => el.getClientRects().length > 0);
    focusables()[0]?.focus();
    const close = (event: KeyboardEvent) => {
      if (supportDialog.current?.open) return;
      if (event.key === 'Escape') setSidebarOpen(false);
      if (event.key === 'Tab') {
        const elements = focusables(),
          first = elements[0],
          last = elements.at(-1);
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last?.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first?.focus();
        }
      }
    };
    document.addEventListener('keydown', close);
    return () => {
      document.body.style.overflow = overflow;
      document.removeEventListener('keydown', close);
      previous?.focus();
    };
  }, [sidebarOpen, mobileNav]);
  const referenceRunId =
    activeRun?.reference_requested &&
    ['completed', 'partially_completed'].includes(activeRun.status)
      ? activeRun.id
      : null;
  useEffect(() => {
    let disposed = false;
    setReferenceResult(null);
    setSelectedReference(null);
    if (referenceRunId && workspace) {
      const sessionId = workspace.session_id;
      const sourceId = viewedReportId || null;
      api<ReferenceLookup>(`/runs/${referenceRunId}/references`)
        .then((data) => {
          if (!disposed) {
            setReferenceResult({
              run_id: referenceRunId,
              session_id: sessionId,
              source_report_id: sourceId,
              data,
            });
            setSelectedReference(
              data.status === 'available' ? data.default_entry_id || null : null,
            );
          }
        })
        .catch(() => {
          if (!disposed)
            setReferenceResult({
              run_id: referenceRunId,
              session_id: sessionId,
              source_report_id: sourceId,
              data: { status: 'load_error', items: [] },
            });
        });
    }
    return () => {
      disposed = true;
    };
  }, [referenceRunId, workspace?.session_id, viewedReportId, connectionRevision, referenceRetry]);
  const validReference =
    referenceResult?.run_id === referenceRunId &&
    referenceResult?.session_id === workspace?.session_id &&
    referenceResult?.source_report_id === (viewedReportId || null)
      ? referenceResult
      : null;
  const comparing =
    !!validReference &&
    validReference.data.status === 'available' &&
    !!selectedReference &&
    validReference.data.items.some((e) => e.id === selectedReference);
  function closeComparison() {
    referenceVideo.current?.pause();
    setSelectedReference(null);
  }
  function openComparison() {
    if (validReference?.data.status !== 'available') return;
    if (assistantDocked && mobileNav) setAssistantOpen(false);
    setSelectedReference(validReference.data.default_entry_id || null);
    window.setTimeout(
      () => practiceVideo.current?.scrollIntoView({ behavior: 'smooth', block: 'center' }),
      0,
    );
  }
  function playBoth() {
    const players = [practiceVideo.current, referenceVideo.current].filter(
      (p): p is HTMLVideoElement => !!p,
    );
    players.forEach((p) => {
      p.currentTime = 0;
    });
    void Promise.all(players.map((p) => p.play())).catch(() =>
      setError(
        '如果浏览器不允许同时播放，请分别点击两个视频的播放按钮。',
      ),
    );
  }
  const sourceMatches =
    savedReport?.id === displayedReportId &&
    savedReport?.session_id === workspace?.session_id &&
    savedReport?.response.prediction?.clip_id === workspace?.clip_id;
  const displayResponse = ['failed', 'rejected'].includes(activeRun?.status || '')
    ? null
    : activeRun?.response?.prediction
      ? activeRun.response
      : sourceMatches
        ? savedReport!.response
        : null;
  const hasFindings = !!displayResponse?.prediction;
  const sourceAvailable = !bound || boundContext?.source_status === 'available';
  const canFollowUp =
    canReview && hasFindings && sourceAvailable && !pending && !busy && !queuedWrite;
  const guideOnly = !!contextError || !sessionCompatible || !!queuedWrite || !!uploadIssue;
  const showChat = llmEnabled && !taskMode && !busy;
  const chatReportId = guideOnly ? null : displayedReportId;
  useEffect(()=>{setTaskMode(false)},[workspace?.session_id]);
  const plannedTools = (() => {
    const plan = [...events]
      .reverse()
      .find((e) => e.kind === 'policy.decision' && e.payload.profile_id);
    const audit = plan?.payload.audit as { selected?: { missing_tools?: unknown } } | undefined;
    const ids = audit?.selected?.missing_tools;
    const remaining =
      Array.isArray(ids) && ids.every((id) => typeof id === 'string')
        ? (ids as string[])
        : caps?.tools || [];
    const visible = new Set([...tools.map((t) => t.request.tool_id), ...remaining]);
    return (caps?.tools || []).filter((id) => visible.has(id));
  })();
  const focusDescription =
    targets.length === caps?.candidate_labels.length
      ? '全部类别'
      : targets.length === 1
        ? caps?.label_names[targets[0]] || '单个类别'
        : `${targets.length}个类别`;
  function openReview(saved: Workspace, id: string | null) {
    if (workspace?.session_id === saved.session_id && runId === id) {
      setSidebarOpen(false);
      setFocusOpen(false);
      return;
    }
    setWorkspace(saved);
    setRun(null);
    setEvents([]);
    setTools([]);
    setError('');
    setLastMessage('');
    setRunId(id);
    setSidebarOpen(false);
    setFocusOpen(false);
  }
  function home() {
    setWorkspace(null);
    setRunId(null);
    setRun(null);
    setEvents([]);
    setTools([]);
    setError('');
    setLastMessage('');
    setFocusOpen(false);
    setSidebarOpen(false);
  }
  function rememberAssistantLayout(open: boolean) {
    try {
      sessionStorage.setItem('cpr.assistantExpanded', String(open));
    } catch {
      /* The panel still works for this page when browser storage is unavailable. */
    }
  }
  function revealAssistant() {
    setTaskMode(false);
    rememberAssistantLayout(true);
    flushSync(() => {
      setAssistantDocked(window.matchMedia('(max-width: 760px)').matches);
      setAssistantOpen(true);
    });
    assistantElement.current?.focus();
  }
  function hideAssistant() {
    rememberAssistantLayout(false);
    flushSync(() => {
      setAssistantDocked(false);
      setAssistantOpen(false);
    });
    assistantTrigger.current?.focus();
  }
  useEffect(() => {
    setAssistantDocked(false);
    setNoteSuggestion(null);
    setUploadIssue('');
  }, [workspace?.session_id]);
  useEffect(() => {
    if (activeRun?.status === 'waiting_user' || contextError) setAssistantOpen(true);
  }, [activeRun?.id, activeRun?.status, contextError]);
  async function addFile(file: File) {
    setUploadIssue('');
    setUploading(true);
    try {
      await upload(file);
      setLastMessage('');
      setFocusOpen(false);
      setSidebarOpen(false);
    } catch (cause) {
      setUploadIssue(cause instanceof Error ? cause.message : '无法添加视频，请重试。');
      throw cause;
    } finally {
      setUploading(false);
      setUploadProgress(null);
    }
  }
  async function ask(goal?: Goal, message = '') {
    if (goal?.intent !== 'analyse') {setTaskMode(true);setAssistantOpen(true);}
    setLastMessage(
      message ||
        (goal?.intent === 'summarise'
          ? '请总结本次复盘。'
          : goal?.intent === 'show_example'
            ? '请查找所选类别的参考视频。'
            : goal?.intent === 'explain'
              ? '请解释所选的分析结果。'
              : goal?.intent === 'manage_memory'
                ? '请更新我保存的关注项。'
                : '请分析本次练习视频。'),
    );
    await send(goal, message);
    if (message) setText('');
    if (
      !assistantDocked &&
      goal?.intent !== 'analyse' &&
      window.matchMedia('(max-width: 1050px)').matches
    )
      assistantElement.current?.scrollIntoView({
        behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth',
        block: 'start',
      });
    setFocusOpen(false);
  }
  async function retryFailedReview() {
    if (!activeRun || !workspace?.asset_id) throw new Error('请先选择要重试的练习。');
    const targetIds = activeRun.review_context?.target_label_ids?.length
      ? activeRun.review_context.target_label_ids
      : caps?.candidate_labels || targets;
    await send(
      {
        intent: 'analyse',
        target_label_ids: targetIds,
        analysis_mode: 'adaptive',
        allow_partial: allowPartial,
        analysis_budget_seconds: reviewBudget,
      },
      '请重新分析上次未完成的练习视频。',
    );
  }
  function focusPicker() {
    return (
      <FocusPicker
        labels={caps?.candidate_labels || []}
        names={caps?.label_names || {}}
        selected={targets}
        disabled={scopeLocked}
        onChange={setTargets}
      />
    );
  }
  function replayVideo() {
    const player = practiceVideo.current;
    if (!player) return;
    if (assistantDocked && mobileNav) setAssistantOpen(false);
    player.currentTime = 0;
    player.scrollIntoView({
      behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth',
      block: 'center',
    });
    void player
      .play()
      .catch(() => setError('点击视频上的播放按钮即可回看。'));
  }

  function continuityPanel() {
    if (!continuity || continuity.session_id !== workspace?.session_id) return null;
    return (
      <PracticeContinuityPanel
        key={`continuity:${workspace.session_id}`}
        data={continuity}
        names={caps?.label_names || {}}
        disabled={pending || busy || !!queuedWrite || !canReview || hasFindings}
        onUse={(id, revision) => void perform(() => usePreviousFocus(id, revision))}
        onUseNotebook={(sid, sourceRevision, revision) =>
          void perform(() =>
            usePreviousFocus(null, revision, { sessionId: sid, revision: sourceRevision }),
          )
        }
      />
    );
  }
  const failed = activeRun?.status === 'failed' || activeRun?.status === 'rejected';
  const canRetryFailedReview =
    activeRun?.status === 'failed' &&
    retryableFailureCodes.has(activeRun.error_code || '') &&
    !!workspace?.asset_id &&
    canReview &&
    !hasFindings;
  const reply =
    activeRun?.status === 'waiting_user' ? (
      <div className="confirmation-card" role="region" aria-label="确认复盘内容">
        <span className="eyebrow">提交前确认</span>
        <h3>这次想复盘什么？</h3>
        <p>
          {activeRun.wait?.scope_confirmation_required
            ? '有多个可能相关的类别，请在下方选择你想了解的内容。'
            : activeRun.wait?.context_code === 'CONTEXT_SOURCE_AMBIGUOUS'
              ? '当前对话对应上方的视频。请确认使用该视频，或从历史记录中打开其他练习。'
              : '请选择任务，并确认要使用的练习。'}
        </p>
        <label className="field-label" htmlFor="intent">
          我想
        </label>
        <select id="intent" value={intent} onChange={(e) => setIntent(e.target.value)}>
          <option value="analyse">分析练习视频</option>
          <option value="explain">了解已保存的结果</option>
          <option value="summarise">生成复盘摘要</option>
          {!!caps?.reference_tools?.length && (
            <option value="show_example">查找参考视频</option>
          )}
        </select>
        {focusPicker()}
        {activeRun.wait?.source_confirmation_required && (
          <label className="source-confirmation">
            <input
              type="checkbox"
              checked={sourceConfirmed}
              onChange={(e) => setSourceConfirmed(e.target.checked)}
            />
            <span>
              使用 <strong>{practiceName(activeRun.wait.bound_video_name || "") || '当前练习'}</strong>
              {activeRun.wait.bound_source_report_id
                ? '及其已保存的复盘结果。'
                : '进行本次复盘。'}
            </span>
          </label>
        )}
        <button
          className="primary full-width"
          disabled={
            pending ||
            !!activeRun.resume_payload ||
            !activeRun.wait?.interrupt_id ||
            (!!activeRun.wait?.source_confirmation_required && !sourceConfirmed) ||
            (!!activeRun.wait?.scope_confirmation_required &&
              intent !== 'summarise' &&
              !targets.length) ||
            (intent === 'analyse' && !targets.length)
          }
          onClick={() => void perform(continueForm)}
        >
          确认并继续 <Icon name="arrow" size={16} />
        </button>
        <button
          className="quiet full-width"
          disabled={pending}
          onClick={() =>
            void perform(async () => {
              await api(`/runs/${activeRun.id}/cancel`, 'POST');
            })
          }
        >
          取消请求
        </button>
      </div>
    ) : busy ? (
      <div className="assistant-thinking" role="status">
        <span className="typing-dots">
          <i />
          <i />
          <i />
        </span>
        <p>
          {tools.length
            ? '正在分析视频。完成后，你可以在这里查看结果或继续提问。'
            : '正在准备复盘…'}
        </p>
      </div>
    ) : activeRun?.reference_requested &&
      ['completed', 'partially_completed'].includes(activeRun.status) ? (
      <ReferenceAnswer
        data={validReference?.data || null}
        names={caps?.label_names || {}}
        onOpen={openComparison}
        onRetry={() => setReferenceRetry((n) => n + 1)}
      />
    ) : activeRun?.response?.prediction ? (
      <GroundedReview
        key={`${activeRun.report_id}:${connectionRevision}`}
        reportId={activeRun.report_id}
        onReplay={workspace?.asset_id ? replayVideo : undefined}
      />
    ) : activeRun?.status === 'cancelled' ? (
      <div className="assistant-note">
        <Icon name="info" />
        <p>请求已取消，仍可查看已保存的复盘记录。</p>
      </div>
    ) : failed ? (
      <div className="assistant-note">
        <Icon name="info" />
        <p>
          请求未完成。你可以重新打开已保存的记录，或添加其他视频。
        </p>
      </div>
    ) : activeRun?.response?.memory_receipts?.length ? (
      <div className="assistant-answer">
        <div className="answer-author">
          <Icon name="bookmark" size={16} />
          <strong>已更新关注项</strong>
        </div>
        <p>
          新的关注项已保存，已有报告中的结果保持不变。
        </p>
      </div>
    ) : activeRun?.response ? (
      <div className="assistant-note">
        <Icon name="info" />
        <p>当前请求还没有分析结果。请先开始复盘。</p>
      </div>
    ) : null;

  let pageTitle = '开始练习复盘';
  if (workspace) {
    if (failed) pageTitle = '复盘中断';
    else if (activeRun?.status === 'waiting_user') pageTitle = '请确认复盘请求';
    else if (busy) pageTitle = '正在复盘';
    else pageTitle = hasFindings ? '练习复盘结果' : '练习视频';
  }

  return (
    <div className="app-shell">
      {sidebarOpen && (
        <button
          className="sidebar-scrim"
          aria-label="收起练习列表"
          onClick={() => setSidebarOpen(false)}
        />
      )}
      <aside
        ref={sidebarElement}
        className={`app-sidebar ${sidebarOpen ? 'is-open' : ''}`}
        aria-label="练习导航"
        inert={mobileNav && !sidebarOpen}
      >
        <button
          className="icon-button mobile-sidebar-close"
          aria-label="收起练习列表"
          onClick={() => setSidebarOpen(false)}
        >
          <Icon name="close" />
        </button>
        <button
          className="brand"
          onClick={home}
          disabled={pending || busy || !!queuedWrite}
          aria-label="CPR 复盘首页"
        >
          <span className="brand-mark">
            <svg viewBox="0 0 32 32" aria-hidden="true">
              <path
                d="M4 17h6l3-9 5 17 3-8h7"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </span>
          <span>
            CPR<span className="brand-subtitle">练习复盘</span>
          </span>
        </button>
        <button
          className="primary new-review"
          disabled={pending || busy || !!queuedWrite || !caps || !health}
          onClick={() => fileInput.current?.click()}
        >
          <Icon name="plus" size={18} /> 新建练习
        </button>
        <HistoryPanel
          workspace={workspace}
          runId={runId}
          refreshKey={`${runId || ''}:${activeRun?.status || ''}:${connectionRevision}`}
          disabled={pending || busy}
          names={caps?.label_names || {}}
          onOpen={openReview}
        />
        <div className="sidebar-bottom">
          <div className="practice-space">
            <span className="space-avatar">练</span>
            <div>
              <strong>个人练习空间</strong>
              <small>每次专注一段练习</small>
            </div>
          </div>
          <button
            className="sidebar-text-button technical-trigger"
            onClick={() => supportDialog.current?.showModal()}
          >
            <Icon name="settings" size={15} /> 技术详情
          </button>
        </div>
      </aside>
      <div className="main-shell" inert={mobileNav && sidebarOpen}>
        <header className="workspace-header">
          <div>
            <button
              className="icon-button mobile-menu"
              aria-label="打开练习列表"
              aria-expanded={sidebarOpen}
              onClick={() => setSidebarOpen((v) => !v)}
            >
              <Icon name="menu" />
            </button>
            <span className="header-section">我的练习</span>
            <Icon name="chevron" size={13} />
            <span>{workspace ? '复盘' : '开始使用'}</span>
          </div>
          <span
            className={`service-status ${health ? 'online' : connectionIssue ? 'offline' : ''}`}
          >
            <i />
            {health ? '已连接' : connectionIssue ? '正在重连' : '正在连接…'}
          </span>
        </header>
        <main className="product-main">
          {(connectionIssue || readInterrupted) && (
            <section
              className="connection-notice warning"
              role="status"
              aria-label="恢复连接"
            >
              <Icon name="info" size={20} />
              <div>
                <strong>
                  {connectionIssue ? '连接已中断' : '已暂停实时更新'}
                </strong>
                <p>
                  复盘可能仍在进行，请保持此页面打开。重新连接不会重复分析。
                  {lastReadAt ? `上次更新于${new Date(lastReadAt).toLocaleTimeString('zh-CN')}。` : ''}
                </p>
              </div>
              <button className="secondary" onClick={() => checkConnection.current()}>
                检查连接
              </button>
            </section>
          )}
          {queuedWrite && !pending && (
            <section
              className="request-recovery"
              role="status"
              aria-label="待确认的复盘请求"
            >
              <Icon name="refresh" size={20} />
              <div>
                <strong>核对已提交的请求</strong>
                <p>
                  尚未收到以下练习的提交回执： {practiceName(queuedWrite.workspace.name)}。请先恢复原请求，系统会使用原编号查询进度，避免重复提交。
                </p>
              </div>
              <button
                className="secondary"
                disabled={pending || !health}
                onClick={() => void perform(recoverReview)}
              >
                恢复已提交的请求
              </button>
            </section>
          )}
          {storageNotice && (
            <p className="storage-notice" role="status">
              浏览器暂时无法保存本地数据。请保持页面打开，直到收到回执。服务器上的记录仍可在“我的练习”中查看。
            </p>
          )}

          <div className="page-heading">
            <div>
              <span className="eyebrow">CPR 练习复盘</span>
              <h1>{pageTitle}</h1>
              <p>
                {workspace
                  ? practiceName(workspace.name)
                  : '选择一段 CPR 练习视频，回看动作并查看分析结果。'}
              </p>
            </div>
            {hasFindings && displayedReportId && (
              <ReportExport key={displayedReportId} reportId={displayedReportId} />
            )}
          </div>
          {error && (
            <div className="alert" role="alert">
              <Icon name="info" size={19} />
              <span>{error}</span>
              {uploadIssue && uploadIssue === error && !assistantOpen && (
                <button className="quiet" onClick={revealAssistant}>
                  上传帮助
                </button>
              )}
              <button
                className="icon-button"
                onClick={() => setError('')}
                aria-label="关闭错误提示"
              >
                <Icon name="close" size={16} />
              </button>
            </div>
          )}
          {!real && caps && (
            <p className="training-notice">
              预览模式下尚未连接 CPR 视频分析服务。
            </p>
          )}
          <nav className="practice-shortcuts" aria-label="复盘导航">
            {hasFindings && (
              <a href="#review-evidence">
                <Icon name="book" size={16} /> 查看分析依据
              </a>
            )}
            {workspace ? (
              <a href="#practice-video">
                <Icon name="play" size={16} /> 回看视频
              </a>
            ) : (
              <a href="/demo">
                <Icon name="play" size={16} /> 浏览演示案例
              </a>
            )}
            <a
              href="#review-assistant"
              onClick={(event) => {
                event.preventDefault();
                revealAssistant();
              }}
            >
              <Icon name="chat" size={16} /> 复盘助手
            </a>
          </nav>
          <div className={`review-layout ${assistantOpen ? '' : 'assistant-folded'}`}>
            {!assistantOpen && (
              <button
                ref={assistantTrigger}
                className="assistant-launch"
                aria-controls="review-assistant"
                aria-expanded={false}
                onClick={revealAssistant}
              >
                <Icon name="chat" size={18} /> 打开复盘助手
              </button>
            )}
            <div className="practice-column" id="practice-review">
              {hasFindings && displayResponse && (
                <section className="surface findings-overview" aria-label="结果概览">
                  <h2>{busy ? '上次保存的结果' : '复盘概览'}</h2>
                  {!sessionCompatible && (
                    <p role="status">旧版报告 · 可查看和导出。请用原视频新建练习以使用当前模型。</p>
                  )}
                  {caps && Object.keys(displayResponse.target_states).length < Object.keys(caps.label_names).length && (
                    <p>此处仅显示本次所选类别。可在「复盘历史」中打开原始视频复盘，查看当时的检查范围。</p>
                  )}
                  <ResultSummary
                    key={displayedReportId}
                    claims={displayResponse.classification_claims}
                    assessment={displayResponse.module_assessment}
                    targetStates={displayResponse.target_states}
                    names={caps?.label_names || {}}
                  />
                  <p className="muted" role="note">
                    未标记不代表动作合格。从模拟人头端拍摄时，双臂重叠可能被误判为单手按压。若看不清两侧手腕和肘部，请从侧前方重拍后再复盘。
                  </p>
                </section>
              )}
              <section
                className="surface video-card"
                tabIndex={-1}
                id="practice-video"
                aria-label="练习视频"
              >
                {workspace && (
                  <div className="card-heading">
                    <h2>练习录像</h2>
                    <button
                      className="quiet replace-video"
                      disabled={pending || busy || !!queuedWrite}
                      onClick={() => fileInput.current?.click()}
                    >
                      <Icon name="upload" size={15} /> 更换视频
                    </button>
                  </div>
                )}
                <div className={workspace?.asset_id && !comparing ? 'recording-layout' : undefined}>
                  <div className="recording-media">
                    {workspace?.asset_id ? (
                      <div className={`video-comparison-grid ${comparing ? 'is-comparing' : ''}`}>
                        <div className="practice-video-pane">
                          {comparing && (
                            <div className="comparison-pane-heading">
                              <span>
                                <Icon name="play" size={14} /> 我的练习
                              </span>
                            </div>
                          )}
                          <div className="video-frame">
                            <video
                              ref={practiceVideo}
                              key={`${workspace.asset_id}:${mediaRevision}`}
                              controls
                              preload="metadata"
                              src={`/api/assets/${workspace.asset_id}/media`}
                              aria-label="练习视频播放器"
                              onError={() => setMediaError(true)}
                              onLoadedMetadata={() => setMediaError(false)}
                            />
                          </div>
                          {mediaError && (
                            <div className="media-unavailable" role="status">
                              <Icon name="info" />
                              <strong>视频播放失败。</strong>
                              <p>
                                已保存的复盘记录不受影响。请重试播放，或使用原视频新建练习。
                              </p>
                              <button
                                className="secondary"
                                onClick={() => {
                                  setMediaError(false);
                                  setMediaRevision((v) => v + 1);
                                }}
                              >
                                重新播放
                              </button>
                            </div>
                          )}
                          {comparing && (
                            <p className="reference-label">
                              已保存的结果仍与此视频关联。
                            </p>
                          )}
                        </div>
                        {comparing && validReference && selectedReference && (
                          <ReferenceComparison
                            data={validReference.data}
                            runId={validReference.run_id}
                            selectedId={selectedReference}
                            onSelect={(id) => {
                              referenceVideo.current?.pause();
                              setSelectedReference(id);
                            }}
                            onClose={closeComparison}
                            onPlayBoth={playBoth}
                            videoRef={referenceVideo}
                          />
                        )}
                      </div>
                    ) : (
                      <div className="upload-layout">
                        <div
                          className={`upload-zone ${dragging ? 'is-dragging' : ''}`}
                          onDragOver={(e) => {
                            e.preventDefault();
                            if (!pending && !busy && caps && health) setDragging(true);
                          }}
                          onDragLeave={() => setDragging(false)}
                          onDrop={(e) => {
                            e.preventDefault();
                            setDragging(false);
                            if (pending || busy || !!queuedWrite || !caps || !health) return;
                            const files = e.dataTransfer.files;
                            if (files.length !== 1) {
                              setError('每次只能添加一个视频。');
                              return;
                            }
                            void perform(() => addFile(files[0]));
                          }}
                        >
                          <span className="upload-symbol">
                            <Icon name="upload" size={29} />
                          </span>
                          <h3>{uploading ? '正在添加练习…' : '添加练习视频'}</h3>
                          <p>将视频拖到这里，或选择本地文件。</p>
                          <button
                            className="primary"
                            disabled={pending || busy || !!queuedWrite || !caps || !health}
                            onClick={() => fileInput.current?.click()}
                          >
                            <Icon name="plus" size={17} />
                            {uploading
                              ? caps?.upload_preflight
                                ? '正在上传并检查…'
                                : '正在添加视频…'
                              : '选择视频'}
                          </button>
                        </div>
                        <div className="upload-guidance">
                          <h3>视频要求</h3>
                          <ul>
                            <li>MP4、MOV 或 WebM · 最大 50 MiB</li>
                            <li>单机位 · 分辨率最高 3840 × 2160</li>
                            <li>建议从模拟人侧前方斜拍，拍全肩、肘、手腕和按压区域。避免从头顶方向顺着身体拍摄。</li>
                            <li>8 至 1125 帧 · 最长 45 秒</li>
                          </ul>
                          <p className="clip-limits">
                            帧数和时长需同时满足。30 帧/秒最多 37.5 秒，60 帧/秒最多 18.75 秒。
                          </p>
                          <p className="privacy-note" role="note">
                            <Icon name="lock" size={14} /> 视频仅保存在当前复盘工作区。{' '}
                            {caps
                              ? llmEnabled
                                ? 'DeepSeek 可处理你的提问及选定的分析结果。'
                                : '离线模式不会调用外部 AI 服务。'
                              : '正在检查助手模式…'}
                          </p>
                        </div>
                      </div>
                    )}
                    <input
                      ref={fileInput}
                      type="file"
                      accept=".mp4,.mov,.webm"
                      hidden
                      aria-label="上传练习视频"
                      onChange={(e) => {
                        const file = e.target.files?.[0];
                        if (file) void perform(() => addFile(file));
                        e.target.value = '';
                      }}
                    />
                    {uploadProgress && (
                      <div
                        className="upload-progress-note"
                        role="status"
                        aria-label="视频上传进度"
                      >
                        <Icon name="upload" size={16} />
                        <strong>
                          {uploadProgress.phase === 'checking'
                            ? '正在检查视频兼容性…'
                            : `正在上传视频 · ${uploadProgress.percent}%`}
                        </strong>
                        <progress max={100} value={uploadProgress.percent} />
                        <span>点击“开始复盘”后才会分析视频。</span>
                      </div>
                    )}
                    <div className="video-caption">
                      <span>
                        <Icon name="play" size={14} />
                        {displayResponse?.prediction
                          ? `${(displayResponse.prediction.decoded_frames / displayResponse.prediction.reported_fps).toFixed(0)} 秒 · 整段视频`
                          : '一段完整练习'}
                      </span>
                      <span>单机位</span>
                    </div>
                    {fileCheck && fileCheck.asset_id === workspace?.asset_id && (
                      <p className="file-check-status" role="status">
                        文件检查通过 · {fileCheck.decoded_frames} 帧 ·{' '}
                        {fileCheck.duration_seconds.toFixed(1)} 秒 · {fileCheck.dimensions_hw[1]} ×{' '}
                        {fileCheck.dimensions_hw[0]}（仅检查文件兼容性）
                      </p>
                    )}
                  </div>
                  <div className="recording-actions">
                    {hasFindings && !!caps?.reference_tools?.length && (
                      <button
                        className="secondary recording-reference"
                        disabled={!canFollowUp}
                        onClick={() =>
                          void perform(() =>
                            ask({
                              intent: 'show_example',
                              target_label_ids: targets,
                              analysis_mode: 'existing_only',
                            }),
                          )
                        }
                      >
                        <Icon name="book" size={15} /> 查找参考视频
                      </button>
                    )}
                    <div className="video-controls">
                      <button
                        className={`focus-toggle ${focusOpen ? 'selected' : ''}`}
                        aria-expanded={focusOpen}
                        disabled={scopeLocked || !caps}
                        onClick={() => setFocusOpen((v) => !v)}
                      >
                        <Icon name="settings" size={16} />
                        <span>关注范围： {focusDescription}</span>
                        <Icon name="chevron" size={14} />
                      </button>
                      <button
                        className="primary start-review"
                        disabled={pending || busy || !!queuedWrite || !canReview || !targets.length}
                        onClick={() =>
                          void perform(() =>
                            ask({
                              allow_partial: allowPartial,
                              analysis_budget_seconds: reviewBudget,
                              intent: hasFindings && sourceAvailable ? 'explain' : 'analyse',
                              target_label_ids: targets,
                              analysis_mode:
                                hasFindings && sourceAvailable ? 'existing_only' : 'adaptive',
                            }),
                          )
                        }
                      >
                        {busy
                          ? '正在复盘'
                          : hasFindings && sourceAvailable
                            ? '查看所选结果'
                            : '开始复盘'}
                        <Icon name="arrow" size={17} />
                      </button>
                    </div>
                    <details className="review-options">
                      <summary>复盘选项</summary>
                      <div className="review-options-body">
                        <label htmlFor="review-time-limit">时间上限</label>
                        <select
                          id="review-time-limit"
                          value={reviewBudget}
                          disabled={!workspace || pending || busy || !!queuedWrite}
                          onChange={(e) => setReviewBudget(Number(e.target.value))}
                        >
                          <option value={900}>15 分钟 · 优先完整检查</option>
                          <option value={300}>5 分钟</option>
                          <option value={180}>3 分钟</option>
                        </select>
                        <label className="partial-consent">
                          <input
                            type="checkbox"
                            checked={allowPartial}
                            disabled={!workspace || pending || busy || !!queuedWrite}
                            onChange={(e) => setAllowPartial(e.target.checked)}
                          />
                          <span>时间不足时，允许只检查部分类别。</span>
                        </label>
                        <p>
                          未检查的类别会单独列出，稍后可继续补查。系统会保守估算耗时，实际完成时间可能有变化。
                        </p>
                      </div>
                    </details>
                    {focusOpen && (
                      <div className="focus-drawer">
                        {focusPicker()}
                        <div className="saved-focus">
                          <span>
                            <Icon name="bookmark" size={15} />
                            {preferences.length
                              ? '已保存的关注项：' +
                                preferences[0].label_ids
                                  .map((i) => caps?.label_names[i] || '类别')
                                  .join('、')
                              : '保存关注项，下次练习时可以直接使用。'}
                          </span>
                          <div>
                            {!!preferences.length && (
                              <>
                                <button
                                  className="quiet"
                                  disabled={scopeLocked}
                                  onClick={() =>
                                    setTargets(
                                      preferences[0].label_ids.filter((i) =>
                                        caps?.candidate_labels.includes(i),
                                      ),
                                    )
                                  }
                                >
                                  使用已保存的关注项
                                </button>
                                <button
                                  className="quiet"
                                  disabled={pending || busy || !!queuedWrite || !canReview}
                                  onClick={() =>
                                    void perform(() =>
                                      ask({
                                        intent: 'manage_memory',
                                        memory_commands: [{ operation: 'forget_preference' }],
                                      }),
                                    )
                                  }
                                >
                                  清除关注项
                                </button>
                              </>
                            )}
                            <button
                              className="quiet"
                              disabled={
                                pending || busy || !!queuedWrite || !canReview || !targets.length
                              }
                              onClick={() =>
                                void perform(() =>
                                  ask({
                                    intent: 'manage_memory',
                                    memory_commands: [
                                      { operation: 'remember_focus', label_ids: targets },
                                    ],
                                  }),
                                )
                              }
                            >
                              保存关注项
                            </button>
                          </div>
                        </div>
                      </div>
                    )}
                    <details className="video-requirements">
                      <summary>
                        <Icon name="info" size={13} /> 录制与复盘建议
                      </summary>
                      <p>
                        请上传固定机位拍摄的完整 CPR 练习视频，确保人物和练习区域清晰可见。视频应为 8 至 1125 帧，时长不超过 45 秒，分辨率不超过 3840 × 2160。系统只分析整段视频，无法标出错误发生的具体时间。
                      </p>
                    </details>
                  </div>
                </div>
              </section>
              {!hasFindings && continuityPanel()}
              {continuityError && (
                <div className="continuity-unavailable" role="status">
                  {continuityError}{' '}
                  <button className="quiet" onClick={() => setContinuityRefresh((v) => v + 1)}>
                    重试
                  </button>
                </div>
              )}
              {busy && tools.length > 0 && (
                <AnalysisProgress
                  status={activeRun?.status || 'queued'}
                  tools={tools}
                  toolIds={plannedTools}
                  reused={false}
                  startedAt={activeRun?.created_at}
                />
              )}
              {failed ? (
                <section className="surface review-failure" role="status">
                  <span className="failure-symbol">
                    <Icon name="info" size={25} />
                  </span>
                  <h2>本次复盘未完成。</h2>
                  <p>
                    {activeRun?.error_code === 'M4_BUDGET_INSUFFICIENT'
                      ? '所选检查超出时间预算。请在“复盘选项”中延长时间或允许部分检查。视频仍已保留。'
                      : canRetryFailedReview
                        ? '处理过程中出现临时故障。视频已保留，可以重新分析。'
                        : activeRun?.error_code?.startsWith('CONTEXT_')
                          ? '本次请求关联的记录已不可用。请打开其他记录或重新添加视频。'
                          : '无法处理视频或分析结果。请选择其他完整练习视频，或打开已保存的记录。'}
                  </p>
                  {activeRun?.error_code === 'M4_BUDGET_INSUFFICIENT' && (
                    <button
                      className="primary"
                      disabled={pending || busy || !!queuedWrite || !canReview}
                      onClick={() =>
                        void perform(() =>
                          ask({
                            intent: 'analyse',
                            target_label_ids:
                              activeRun?.review_context?.target_label_ids || targets,
                            analysis_mode: 'adaptive',
                            allow_partial: false,
                            analysis_budget_seconds: 900,
                          }),
                        )
                      }
                    >
                      延长时间并重试
                    </button>
                  )}
                  {canRetryFailedReview && (
                    <button
                      className="primary previous-review-button"
                      disabled={pending || busy || !!queuedWrite}
                      onClick={() => void perform(retryFailedReview)}
                    >
                      重新分析
                    </button>
                  )}
                  {sourceMatches && savedReport?.run_id && (
                    <button
                      className="secondary previous-review-button"
                      disabled={pending}
                      onClick={() => workspace && openReview(workspace, savedReport.run_id)}
                    >
                      打开上次复盘记录
                    </button>
                  )}
                  <button
                    className="secondary"
                    onClick={() => fileInput.current?.click()}
                    disabled={pending || busy || !!queuedWrite}
                  >
                    <Icon name="upload" size={15} /> 选择其他视频
                  </button>
                </section>
              ) : hasFindings && displayResponse ? (
                <section
                  className="surface findings-card"
                  tabIndex={-1}
                  id="review-evidence"
                  aria-label="练习复盘结果"
                >
                  <div className="card-heading">
                    <div>
                      <h2>分析依据</h2>
                    </div>
                    <span className="pill neutral">已保存复盘</span>
                  </div>
                  {displayResponse.visual_processing && (
                    <p className="visual-evidence-status" role="status">
                      已核对画面 · 共抽取 {displayResponse.visual_processing.sampled_frames}{' '}
                      帧，结果针对整段视频。
                    </p>
                  )}
                  {displayResponse.scheduling?.partial_scope_authorised && (
                    <div className="partial-result-note" role="status">
                      <strong>
                        部分检查 ·{' '}
                        {
                          Object.values(displayResponse.target_states).filter(
                            (s) => s !== 'not_evaluated',
                          ).length
                        }{' '}
                        / {Object.keys(displayResponse.target_states).length} 项已检查
                      </strong>
                      <p>
                        受时间预算限制，本次按你的设置只检查了部分类别。未检查：{' '}
                        {Object.entries(displayResponse.target_states)
                          .filter(([, s]) => s === 'not_evaluated')
                          .map(([k]) => caps?.label_names[Number(k)] || k)
                          .join('、')}
                        。未检查的类别不能视为未发现异常。
                      </p>
                    </div>
                  )}
                  {displayResponse.prediction?.analysis_route === 'body-qualified-v1' && (
                    <div
                      className="scope-route-note"
                      role="region"
                      aria-label="本次分析范围"
                    >
                      <strong>姿态专项复盘</strong>
                      <p>
                        已检查单手按压、手臂弯曲、站姿和按压频率偏慢。其余类别及依赖 RGB 画面的检查未执行，无法据此确认 CPR 动作正确。
                      </p>
                      <button
                        className="quiet"
                        disabled={!canFollowUp}
                        onClick={() =>
                          void perform(() =>
                            ask({
                              intent: 'analyse',
                              target_label_ids: caps?.candidate_labels || [],
                              analysis_mode: 'adaptive',
                            }),
                          )
                        }
                      >
                        扩展至全部类别 <Icon name="arrow" size={14} />
                      </button>
                    </div>
                  )}
                  {Object.values(displayResponse.target_states).includes('not_evaluated') && (
                    <p className="scope-not-checked" role="status">
                      部分类别尚未分析，不能视为未发现异常。你可以扩大复盘范围继续检查。
                    </p>
                  )}
                  <EvidencePanel
                    key={`evidence:${displayedReportId}:${connectionRevision}`}
                    reportId={displayedReportId}
                    claims={displayResponse.classification_claims}
                    assessment={displayResponse.module_assessment}
                    disabled={!canFollowUp}
                    onExplain={(id) => {
                      revealAssistant();
                      if (llmEnabled && questionAction.current) {
                        const label = caps?.label_names[id] || '这项动作';
                        questionAction.current('请解释「' + label + '」的结果和判断依据，回放时该看什么？');
                        return;
                      }
                      setTargets([id]);
                      void perform(() =>
                        ask({
                          intent: 'explain',
                          target_label_ids: [id],
                          analysis_mode: 'existing_only',
                        }),
                      );
                    }}
                  />
                  <div className="recap-invitation">
                    <span className="recap-icon">
                      <Icon name="bookmark" />
                    </span>
                    <div>
                      <strong>保存一份摘要，方便下次练习前回顾。</strong>
                      <p>摘要将包含当前显示的类别和待确认项。</p>
                    </div>
                    <button
                      className="secondary"
                      disabled={!canFollowUp}
                      onClick={() =>
                        void perform(() =>
                          ask({
                            intent: 'summarise',
                            target_label_ids: displayResponse.classification_claims.map(
                              (c) => c.label_id,
                            ),
                            analysis_mode: 'existing_only',
                          }),
                        )
                      }
                    >
                      生成摘要 <Icon name="arrow" size={15} />
                    </button>
                  </div>
                  {caps?.review_workspace_tools && displayedReportId && (
                    <ReviewComparison
                      key={`record-comparison:${displayedReportId}`}
                      reportId={displayedReportId}
                    />
                  )}
                </section>
              ) : null}
              {hasFindings && continuityPanel()}
              {caps?.review_workspace_tools && workspace && (
                <NotebookPanel
                  key={`notebook:${workspace.session_id}`}
                  sessionId={workspace.session_id}
                  names={caps.label_names}
                  suggestedIds={
                    noteSuggestion?.session === workspace.session_id &&
                    noteSuggestion.report === displayedReportId
                      ? noteSuggestion.ids
                      : []
                  }
                  onSuggestionUsed={() => setNoteSuggestion(null)}
                  onSaved={() => setContinuityRefresh((v) => v + 1)}
                />
              )}
              <p className="training-note">
                <Icon name="info" size={14} /> 仅供训练复盘。模型提示不能证明 CPR 动作正确。
              </p>
            </div>
            <aside
              ref={assistantElement}
              hidden={!assistantOpen}
              tabIndex={-1}
              onKeyDown={(event) => {
                if (event.key === 'Escape' && !event.nativeEvent.isComposing) hideAssistant();
              }}
              id="review-assistant"
              className={`surface assistant-panel ${assistantDocked ? 'assistant-docked' : ''}`}
              aria-label="练习复盘助手"
            >
              <div className="assistant-heading">
                <span className="assistant-icon">
                  <Icon name="spark" size={21} />
                </span>
                <div>
                  <h2>复盘助手</h2>
                  <p>
                    {llmEnabled
                      ? showChat ? 'DeepSeek · 中英文' : '任务与历史'
                      : '分步了解本次复盘'}
                  </p>
                </div>
                <PracticeGuide />
                <button
                  className="icon-button"
                  aria-label="收起复盘助手"
                  aria-expanded={true}
                  aria-controls="review-assistant"
                  onClick={hideAssistant}
                >
                  <Icon name="close" size={16} />
                </button>
                <span
                  className="assistant-online"
                  style={{background: llmEnabled && caps?.llm.connection_verified ? '#1a876d' : '#91a2a1'}}
                  title={llmEnabled ? (caps?.llm.connection_verified ? 'DeepSeek 已成功连接' : 'DeepSeek 已配置，首次提问后验证') : '引导式复盘可用'}
                />
              </div>
              {llmEnabled && <>
                <div className="pc-tabs" role="group" aria-label="助手模式">
                  <button type="button" disabled={busy} aria-pressed={showChat} onClick={()=>setTaskMode(false)}>智能问答</button>
                  <button type="button" aria-pressed={!showChat} onClick={()=>setTaskMode(true)}>复盘任务</button>
                </div>
                <PracticeChat key={JSON.stringify([workspace?.session_id,chatReportId])}
                  screen={uploadIssue?'upload_error':!sessionCompatible?'legacy':contextError||error?'error':pending||queuedWrite?'pending':chatReportId?'results':workspace?'ready':'start'}
                  problem={uploadIssue || contextError || error}
                  action={questionAction} active={showChat} session={workspace?.session_id||null}
                  report={chatReportId} name={workspace?.name}
                  disabled={!health||pending||busy}
                  onVerified={()=>setCaps(c=>c?{...c,llm:{...c.llm,connection_verified:true}}:c)} />
              </>}
              {!showChat && <>
              {(!workspace || uploadIssue) && (
                <div className="assistant-upload-help">
                  <strong>
                    {uploadIssue ? '解决上次上传问题' : '请先添加视频'}
                  </strong>
                  <p>
                    {uploadIssue && error === uploadIssue
                      ? '上传提示中列出了未通过的检查项，你可以在这里重新选择文件。'
                      : uploadIssue ||
                        '请选择单机位 MP4、MOV 或 WebM 视频，文件不超过 50 MiB，时长不超过 45 秒，共 8 至 1125 帧。'}
                  </p>
                  <button
                    className="quiet"
                    disabled={pending || busy || !!queuedWrite || !caps || !health}
                    onClick={() => fileInput.current?.click()}
                  >
                    {uploadIssue ? '重新选择视频' : '选择练习视频'}
                  </button>
                </div>
              )}
              {bound && workspace && (
                <ContextPanel
                  context={boundContext}
                  labelNames={caps?.label_names || {}}
                  error={contextError}
                  onRetry={() => setContextRevision((v) => v + 1)}
                  activity={
                    activeRun?.status === 'waiting_user'
                      ? 'waiting'
                      : busy
                        ? 'reviewing'
                        : undefined
                  }
                />
              )}
              <ReviewConversation
                key={workspace?.session_id || 'empty'}
                sessionId={workspace?.session_id || null}
                runId={runId}
                status={activeRun?.status}
                currentReply={reply}
                disabled={pending || busy || !!queuedWrite}
                onOpen={(id) => workspace && openReview(workspace, id)}
                names={caps?.label_names || {}}
                pendingMessage={lastMessage}
              />
              <div className="assistant-actions">
                {caps?.review_workspace_tools && workspace && displayedReportId && (
                  <button
                    disabled={!canFollowUp || !targets.length}
                    onClick={() => {
                      if (assistantDocked && mobileNav) setAssistantOpen(false);
                      setNoteSuggestion({
                        session: workspace.session_id,
                        report: displayedReportId,
                        ids: [...targets],
                      });
                      requestAnimationFrame(() =>
                        document.getElementById('notebook-suggestion')?.focus(),
                      );
                    }}
                  >
                    <Icon name="bookmark" size={14} /> 起草练习笔记
                  </button>
                )}
                {!!caps?.reference_tools?.length && (
                  <button
                    disabled={
                      pending ||
                      busy ||
                      !!queuedWrite ||
                      !canReview ||
                      (hasFindings && !sourceAvailable)
                    }
                    onClick={() =>
                      void perform(() =>
                        ask({
                          intent: 'show_example',
                          target_label_ids: targets,
                          analysis_mode: 'existing_only',
                        }),
                      )
                    }
                  >
                    <Icon name="book" size={14} /> 对照参考视频
                  </button>
                )}

                <button
                  disabled={!canFollowUp || !targets.length}
                  onClick={() =>
                    void perform(() =>
                      ask({
                        intent: 'explain',
                        target_label_ids: targets,
                        analysis_mode: 'existing_only',
                      }),
                    )
                  }
                >
                  <Icon name="chat" size={14} /> 解释所选结果
                </button>
                <button
                  disabled={!canFollowUp}
                  onClick={() =>
                    void perform(() =>
                      ask({
                        intent: 'summarise',
                        target_label_ids:
                          displayResponse?.classification_claims.map((c) => c.label_id) || [],
                        analysis_mode: 'existing_only',
                      }),
                    )
                  }
                >
                  <Icon name="bookmark" size={14} /> 生成摘要
                </button>
              </div>
              <form
                className="message-composer"
                aria-label="提交复盘任务"
                onSubmit={(e) => {
                  e.preventDefault();
                  if (
                    !pending &&
                    !busy &&
                    !queuedWrite &&
                    canReview &&
                    draftSession === workspace?.session_id &&
                    text.trim()
                  )
                    void perform(() => ask(undefined, text));
                }}
              >
                <label className="sr-only" htmlFor="task-request-text">
                  你的问题
                </label>
                <textarea
                  id="task-request-text"
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                  placeholder={
                    workspace ? '输入任务，例如查找手臂弯曲的参考视频' : '添加视频后即可提问…'
                  }
                  maxLength={2000}
                  disabled={pending || busy || !!queuedWrite || !canReview}
                  rows={2}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                      e.preventDefault();
                      e.currentTarget.form?.requestSubmit();
                    }
                  }}
                />
                <div className="composer-bottom">
                  <span>{llmEnabled ? '当前练习' : '引导式复盘'}</span>
                  {!!text && (
                    <span className="draft-status">
                      {storageNotice ? '请保持此页面打开' : '草稿已保存在本机浏览器中'} ·{' '}
                      {text.length}/2000
                    </span>
                  )}
                  <button
                    className="send-message"
                    type="submit"
                    aria-label="提交任务"
                    disabled={
                      pending ||
                      busy ||
                      !!queuedWrite ||
                      !canReview ||
                      draftSession !== workspace?.session_id ||
                      !text.trim()
                    }
                  >
                    <Icon name="arrow" size={19} />
                  </button>
                </div>
              </form>
              <p className="composer-note">
                {llmEnabled
                  ? '此处提交复盘任务。连续追问请使用智能问答。'
                  : '发送后，请在表单中确认任务。'}
              </p>
              </>}
              {busy && activeRun?.status !== 'waiting_user' && (
                <button
                  className="cancel-request quiet"
                  disabled={pending || !!activeRun?.cancel_requested}
                  onClick={() =>
                    activeRun &&
                    void perform(async () => {
                      await api(`/runs/${activeRun.id}/cancel`, 'POST');
                    })
                  }
                >
                  {activeRun?.cancel_requested ? '正在取消…' : '取消请求'}
                </button>
              )}
            </aside>
          </div>
          <footer className="product-footer">
            <span>
              CPR 练习复盘 <i>·</i> 回顾这次练习
            </span>
            <span>复盘记录仅保存在本工作区。</span>
          </footer>
        </main>
      </div>
      <dialog ref={supportDialog} className="support-dialog" aria-label="技术详情">
        <div className="dialog-heading">
          <div>
            <span className="eyebrow">服务信息 · 只读</span>
            <h2>技术详情</h2>
          </div>
          <button
            className="icon-button"
            aria-label="关闭技术详情"
            onClick={() => supportDialog.current?.close()}
          >
            <Icon name="close" />
          </button>
        </div>
        <p className="muted">
          仅供排查故障和查看项目运行情况，不会改变分析结果。
        </p>
        <dl className="support-facts">
          <div>
            <dt>大语言模型</dt>
            <dd>
              {caps?.llm.mode === 'deepseek'
                ? `${caps.llm.model || 'DeepSeek'} · ${caps.llm.connection_verified ? '连接已验证' : '本次启动后尚未验证连接'}`
                : '已关闭 · 使用引导表单和已保存的分析依据'}
            </dd>
          </div>
          <div>
            <dt>追踪编号</dt>
            <dd>{activeRun?.trace_id || '当前没有请求'}</dd>
          </div>
          <div>
            <dt>停止原因</dt>
            <dd>{activeRun?.error_code || '无'}</dd>
          </div>
        </dl>
        <details>
          <summary>状态机与执行记录</summary>
          <ol className="technical-nodes">
            {nodeList.map(([id, name]) => (
              <li key={id}>
                <code>{id}</code>
                <span>{zh(name)}</span>
                <small>
                  {seen.has(id) ? '已执行' : '未执行'}
                  {busy && current === id ? ' · 当前步骤' : ''}
                </small>
              </li>
            ))}
          </ol>
          <details><summary>原始运行数据（JSON）</summary><pre>
            {JSON.stringify(
              {
                tools,
                context: activeRun?.review_context,
                assessment: activeRun?.response?.module_assessment,
                prediction: activeRun?.response?.prediction,
                recent_events: events.slice(-18),
              },
              null,
              2,
            )}
          </pre></details>
        </details>
        <details>
          <summary>算法模块</summary>
          {['M1', 'M2', 'M3', 'M4', 'M5'].map((id) => (
            <p key={id}>
              <strong>{id}</strong> ·{' '}
              {moduleName(id, caps?.module_status?.[id], caps?.module_slots?.[id]?.implementation_id)}
              {caps?.module_slots?.[id]?.kind === 'baseline' ? ' · 待更新' : ''}
            </p>
          ))}
        </details>
        <a href="/docs" target="_blank" rel="noreferrer">
          API 文档 ↗
        </a>
        {!real && caps && (
          <button
            disabled={pending || busy || !!queuedWrite}
            onClick={() =>
              void perform(async () => {
                await demo();
                supportDialog.current?.close();
              })
            }
          >
            加载流程测试样例
          </button>
        )}
      </dialog>
    </div>
  );
}
