export type TracePhase =
  | 'cache'
  | 'resolve'
  | 'safetensors'
  | 'trace'
  | 'lift'
  | 'validate'
  | 'ready';

export interface TraceProgressEvent {
  phase: TracePhase;
  message: string;
  current?: number;
  total?: number;
  detail?: string;
}

export interface TraceReadyPayload {
  target: string;
  revision: string;
  cached: boolean;
}

export class TraceStreamError extends Error {
  status?: number;
  phase?: string;

  constructor(message: string, status?: number, phase?: string) {
    super(message);
    this.name = 'TraceStreamError';
    this.status = status;
    this.phase = phase;
  }
}

interface StreamTraceOptions {
  target: string;
  revision: string;
  batchSize?: number;
  seqLen?: number;
  fetchSafetensorsMeta: boolean;
  signal: AbortSignal;
  onProgress: (ev: TraceProgressEvent) => void;
}

/**
 * Stream live progress events from `POST /api/models/trace/stream` using Fetch + ReadableStream.
 * Resolves with `{ target, revision, cached }` once the validated IR is ready in backend cache.
 */
export async function streamTraceProgress(opts: StreamTraceOptions): Promise<TraceReadyPayload> {
  const res = await fetch('/api/models/trace/stream', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    },
    signal: opts.signal,
    body: JSON.stringify({
      target: opts.target,
      revision: opts.revision,
      batch_size: opts.batchSize ?? 1,
      seq_len: opts.seqLen ?? 16,
      fetch_safetensors_meta: opts.fetchSafetensorsMeta,
    }),
  });

  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    throw new TraceStreamError(body.detail || `HTTP ${res.status}`, res.status);
  }

  if (!res.body) {
    return { target: opts.target, revision: opts.revision, cached: false };
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  let readyPayload: TraceReadyPayload | null = null;

  const dispatchFrame = (rawFrame: string) => {
    const lines = rawFrame.split(/\r?\n/);
    let eventName = 'message';
    const dataLines: string[] = [];
    for (const line of lines) {
      if (!line || line.startsWith(':')) continue;
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (!dataLines.length) return;
    const rawData = dataLines.join('\n');
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(rawData);
    } catch {
      return;
    }

    if (eventName === 'progress') {
      opts.onProgress({
        phase: String(parsed.phase || 'resolve') as TracePhase,
        message: String(parsed.message || ''),
        current: typeof parsed.current === 'number' ? parsed.current : undefined,
        total: typeof parsed.total === 'number' ? parsed.total : undefined,
        detail: typeof parsed.detail === 'string' ? parsed.detail : undefined,
      });
    } else if (eventName === 'ready') {
      readyPayload = {
        target: String(parsed.target || opts.target),
        revision: String(parsed.revision || opts.revision),
        cached: Boolean(parsed.cached),
      };
    } else if (eventName === 'error') {
      throw new TraceStreamError(
        String(parsed.detail || 'Trace failed'),
        typeof parsed.status === 'number' ? parsed.status : 400,
        typeof parsed.phase === 'string' ? parsed.phase : undefined
      );
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (value) {
        buffer += decoder.decode(value, { stream: !done });
        let sepIdx = buffer.search(/\r?\n\r?\n/);
        while (sepIdx !== -1) {
          const frame = buffer.slice(0, sepIdx);
          const sepMatch = buffer.slice(sepIdx).match(/^\r?\n\r?\n/);
          buffer = buffer.slice(sepIdx + (sepMatch ? sepMatch[0].length : 2));
          dispatchFrame(frame);
          sepIdx = buffer.search(/\r?\n\r?\n/);
        }
      }
      if (done) {
        buffer += decoder.decode();
        if (buffer.trim()) {
          dispatchFrame(buffer);
        }
        break;
      }
    }
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // ignore lock release on aborted streams
    }
  }

  return readyPayload ?? { target: opts.target, revision: opts.revision, cached: false };
}
