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
    VIDEO_TOO_SHORT: 'This video is too short. Choose a complete clip with at least 8 frames.',
    VIDEO_TOO_LONG:
      'This video exceeds 900 frames or 45 seconds. Choose a shorter complete practice clip.',
    VIDEO_NOT_DECODABLE: 'This video could not be decoded. Export a playable MP4, MOV or WebM.',
    VIDEO_DIMENSIONS_UNSUPPORTED:
      'Use a fixed resolution no larger than 4K, with each side at least 128 pixels.',
    VIDEO_DIMENSIONS_CHANGED:
      'The frame dimensions change during this video. Export it at a fixed resolution.',
    VIDEO_DECODE_INCOMPLETE:
      'The full video could not be decoded. Export a complete copy and try again.',
    UPLOAD_CHECK_BUSY: 'Another upload is being checked. Wait a moment and try again.',
    UPLOAD_CHECK_TIMEOUT: 'Video checking timed out. Try a shorter clip.',
    UPLOAD_CHECK_UNAVAILABLE:
      'Video checking is temporarily unavailable. Your current practice is unchanged.',
    CONTEXT_CONFIRMATION_CHANGED:
      'This confirmation is out of date. Reopen the request and confirm its source again.',
    NOTEBOOK_CHANGED:
      'Your notes changed in another window. Reload the saved version before saving.',
    STALE_WAIT:
      'This confirmation has already changed. Reopen the request from your practice history.',
  };
  if (code && messages[code]) return messages[code];
  if (code?.startsWith('CONTEXT_'))
    return 'The source could not be confirmed. Reopen the saved review and try again.';
  if (status === 415) return 'Choose a playable MP4, MOV or WebM file.';
  if (status === 413) return 'This video is too large. Choose a clip no larger than 50 MiB.';
  if (status === 409)
    return 'Another request or version change prevents this action. Reopen the practice and try again.';
  if (status === 404 || status === 410)
    return 'This saved source is unavailable. Your other saved practices are still accessible.';
  if (status === 429) return 'The service is busy. Wait a moment before trying again.';
  return 'The service could not complete this request. Please try again when connected.';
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
        'The service response could not be read. Reconnect to check your request.',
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
      'Connection interrupted. Your request may still be running; reconnect before submitting again.',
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
          'Another window is submitting a request. Wait for its response before continuing.',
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
    return Promise.reject(new Error('This file is empty. Choose a complete practice video.'));
  if (file.size > 50 * 1024 * 1024)
    return Promise.reject(new Error('Choose a video no larger than 50 MiB.'));
  if (!/\.(mp4|mov|webm)$/i.test(file.name))
    return Promise.reject(new Error('Choose an MP4, MOV or WebM video.'));
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/assets');
    xhr.timeout = 90000;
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
          new Error('The upload response could not be read. Your existing practice is unchanged.'),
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
          'The video upload lost its connection. Reconnect before choosing the file again.',
        ),
      );
    xhr.ontimeout = () =>
      reject(
        new Error('Uploading and checking took too long. Reconnect or choose a shorter clip.'),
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
