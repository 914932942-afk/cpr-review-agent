export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public code = '',
    public transport = false,
  ) {
    super(message);
  }
}

export function friendlyError(code: string | undefined, status: number): string {
  const messages: Record<string, string> = {
    VIDEO_TOO_SHORT: '视频太短，请选择至少 8 帧的完整练习视频。',
    VIDEO_TOO_LONG:
      '视频超过 1125 帧或 45 秒，请选择较短的完整练习片段。',
    VIDEO_NOT_DECODABLE: '视频无法解码，请导出可播放的 MP4、MOV 或 WebM 文件。',
    VIDEO_DIMENSIONS_UNSUPPORTED:
      '请使用不超过 4K 的固定分辨率，宽和高均不得小于 128 像素。',
    VIDEO_DIMENSIONS_CHANGED:
      '视频分辨率发生变化，请按固定分辨率重新导出。',
    VIDEO_DECODE_INCOMPLETE:
      '视频无法完整解码，请重新导出完整视频后重试。',
    UPLOAD_CHECK_BUSY: '正在检查另一个视频，请稍后重试。',
    UPLOAD_CHECK_TIMEOUT: '视频检查超时，请尝试更短的片段。',
    UPLOAD_CHECK_UNAVAILABLE:
      '视频检查暂不可用，当前练习不受影响。',
    CONTEXT_CONFIRMATION_CHANGED:
      '此确认已过期，请重新打开请求并确认来源。',
    NOTEBOOK_CHANGED:
      '笔记已在其他窗口修改，请先加载最新版本再保存。',
    STALE_WAIT:
      '确认信息已更新，请从练习历史中重新打开请求。',
  };
  if (code && messages[code]) return messages[code];
  if (code?.startsWith('CONTEXT_'))
    return '无法确认来源，请重新打开复盘记录后重试。';
  if (status === 415) return '请选择可播放的 MP4、MOV 或 WebM 视频。';
  if (status === 413) return '文件过大，请选择不超过 50 MiB 的视频。';
  if (status === 409)
    return '其他请求或版本更新影响了本次操作，请重新打开练习后重试。';
  if (status === 404 || status === 410)
    return '该记录的来源不可用，其他练习仍可查看。';
  if (status === 429) return '服务繁忙，请稍后重试。';
  return '暂时无法完成请求，请在连接恢复后重试。';
}

export async function api<T>(
  path: string,
  method = 'GET',
  body?: unknown,
  key?: string,
): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), method === 'GET' ? 15000 : 30000);
  try {
    const response = await fetch('/api' + path, {
      method,
      signal: controller.signal,
      headers: {
        'Content-Type': 'application/json',
        ...(method === 'POST' ? { 'Idempotency-Key': key || crypto.randomUUID() } : {}),
      },
      ...(body !== undefined ? { body: JSON.stringify(body) } : {}),
    });
    let value: any;
    try {
      value = await response.json();
    } catch {
      throw new ApiError(
        '无法读取服务响应，请重新连接并查看请求状态。',
        response.status,
        'INVALID_RESPONSE',
        true,
      );
    }
    if (!response.ok)
      throw new ApiError(
        friendlyError(value.error?.error_code, response.status),
        response.status,
        value.error?.error_code,
      );
    return value as T;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    throw new ApiError(
      '连接中断，请求可能仍在执行。请恢复连接后再提交。',
      0,
      'CONNECTION_INTERRUPTED',
      true,
    );
  } finally {
    window.clearTimeout(timer);
  }
}

export type StoredWorkspace = {
  session_id: string;
  asset_id: string | null;
  clip_id: string | null;
  name: string;
  source_report_id?: string | null;
  bundle_compatible?: boolean;
};
const id = (v: unknown): v is string => typeof v === 'string' && /^[A-Za-z0-9_-]{1,128}$/.test(v);
export function readStored<T>(key: string): T | null {
  try {
    return JSON.parse(localStorage.getItem(key) || 'null');
  } catch {
    return null;
  }
}
export function store(key: string, value: unknown): boolean {
  try {
    value === null
      ? localStorage.removeItem(key)
      : localStorage.setItem(key, JSON.stringify(value));
    return true;
  } catch {
    return false;
  }
}
export function validWorkspace(v: unknown): v is StoredWorkspace {
  if (!v || typeof v !== 'object') return false;
  const w = v as StoredWorkspace;
  return (
    id(w.session_id) &&
    (w.asset_id === null || id(w.asset_id)) &&
    (w.clip_id === null || id(w.clip_id)) &&
    typeof w.name === 'string' &&
    w.name.length <= 500 &&
    (w.source_report_id == null || id(w.source_report_id)) &&
    (w.bundle_compatible === undefined || typeof w.bundle_compatible === 'boolean')
  );
}
export function restoredWorkspace(): StoredWorkspace | null {
  const w = readStored<unknown>('cpr.workspace');
  return validWorkspace(w) ? w : null;
}
export function restoredRun(): string | null {
  const r = readStored<unknown>('cpr.runId');
  return id(r) ? r : null;
}

export type PendingReview = {
  version: 1;
  path: string;
  key: string;
  body: Record<string, unknown>;
  workspace: StoredWorkspace;
  createdAt: number;
};
export const PENDING_KEY = 'cpr.pendingReview.v1';
export async function withSubmissionLock<T>(action: () => Promise<T>): Promise<T> {
  if (!navigator.locks) return action();
  return navigator.locks.request(
    'cpr.review-submission.v1',
    { ifAvailable: true },
    async (lock) => {
      if (!lock)
        throw new Error(
          '另一个窗口正在提交请求，请等待处理结果。',
        );
      return action();
    },
  );
}
export function readPendingReview(): PendingReview | null {
  const q = readStored<PendingReview>(PENDING_KEY);
  if (
    !q ||
    q.version !== 1 ||
    !id(q.key) ||
    !validWorkspace(q.workspace) ||
    typeof q.path !== 'string' ||
    !q.body ||
    typeof q.body !== 'object' ||
    Array.isArray(q.body) ||
    !Number.isFinite(q.createdAt)
  )
    return null;
  const turn = q.path.match(/^\/sessions\/([A-Za-z0-9_-]{1,128})\/turns$/);
  const resume = q.path.match(/^\/runs\/([A-Za-z0-9_-]{1,128})\/resume$/);
  if ((!turn && !resume) || (turn && turn[1] !== q.workspace.session_id)) return null;
  return JSON.stringify(q).length <= 20000 ? q : null;
}

export type UploadState = { phase: 'uploading' | 'checking'; percent: number };
export function uploadVideo<T>(file: File, onProgress: (value: UploadState) => void): Promise<T> {
  if (!file.size)
    return Promise.reject(new Error('文件为空，请选择完整的练习视频。'));
  if (file.size > 50 * 1024 * 1024)
    return Promise.reject(new Error('请选择不超过 50 MiB 的视频。'));
  if (!/\.(mp4|mov|webm)$/i.test(file.name))
    return Promise.reject(new Error('请选择 MP4、MOV 或 WebM 视频。'));
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/assets');
    xhr.timeout = 120000;
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable)
        onProgress({
          phase: e.loaded >= e.total ? 'checking' : 'uploading',
          percent: Math.min(100, Math.round((e.loaded / e.total) * 100)),
        });
    };
    xhr.upload.onload = () => onProgress({ phase: 'checking', percent: 100 });
    xhr.onload = () => {
      let value: any;
      try {
        value = JSON.parse(xhr.responseText);
      } catch {
        reject(
          new Error('无法读取上传结果，原有练习不受影响。'),
        );
        return;
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(value as T);
      else
        reject(
          new ApiError(
            friendlyError(value.error?.error_code, xhr.status),
            xhr.status,
            value.error?.error_code,
          ),
        );
    };
    xhr.onerror = () =>
      reject(
        new Error(
          '上传时连接中断，请恢复连接后重新选择视频。',
        ),
      );
    xhr.ontimeout = () =>
      reject(
        new Error('上传和检查超时，请重新连接或选择较短的视频。'),
      );
    const data = new FormData();
    data.append('file', file);
    onProgress({ phase: 'uploading', percent: 0 });
    xhr.send(data);
  });
}

export type FindingLike = { label_id: number; state: string };
export const reviewState = (
  claim: FindingLike,
  assessment?: { states: Record<string, string> } | null,
): string => assessment?.states[claim.label_id] || claim.state;
