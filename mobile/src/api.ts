export type ModelInfo = { key: string; label: string };
export type Health = {
  status: string;
  models: { road: ModelInfo[]; full: ModelInfo[] };
  default: { road: string | null; full: string | null };
};
export type ModelResult = {
  model: string;
  model_label: string;
  label: string;
  confidence: number;
  probs: Record<string, number>;
  ms: number;
  overlay: string; // base64 JPEG: Grad-CAM over the model input
  road_focus: number | null; // share of Grad-CAM in the lower half (full-image mode only)
};
type RoadFields = { road_view: string | null; road_fraction: number | null; fallback: boolean | null };
export type PredictResult = ModelResult & RoadFields & { road_only: boolean; road_trained: boolean };
export type CompareResult = RoadFields & { road_only: boolean; road_trained: boolean; predictions: ModelResult[] };

/** Error messages are keys of the i18n table when they come from the app itself. */
export class ApiError extends Error {
  constructor(public kind: 'timeout' | 'unreachable' | 'server', message: string) {
    super(message);
  }
}

const TIMEOUT_MS = 180_000; // the first request loads the models on the PC

const clean = (url: string) => url.trim().replace(/\/+$/, '');

async function call<T>(url: string, init?: RequestInit, timeout = TIMEOUT_MS): Promise<T> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeout);
  try {
    const res = await fetch(url, { ...init, signal: ctrl.signal });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        detail = (await res.json()).detail ?? detail;
      } catch {}
      throw new ApiError('server', detail);
    }
    return (await res.json()) as T;
  } catch (e: any) {
    if (e instanceof ApiError) throw e;
    if (e?.name === 'AbortError') throw new ApiError('timeout', 'timeout');
    throw new ApiError('unreachable', String(e?.message ?? e));
  } finally {
    clearTimeout(timer);
  }
}

// The photo is sent as base64 JSON: Expo's fetch does not accept React Native's {uri, name, type} file parts
// in FormData ("Unsupported FormDataPart implementation"), and JSON works the same on iOS, Android and web.
const jsonPost = (body: object): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
});

export const api = {
  health: (server: string) => call<Health>(`${clean(server)}/health`, undefined, 8_000),
  predict: (server: string, imageB64: string, model: string | null, roadOnly: boolean) =>
    call<PredictResult>(`${clean(server)}/predict-json`, jsonPost({ image_b64: imageB64, model, road_only: roadOnly })),
  compare: (server: string, imageB64: string, roadOnly: boolean) =>
    call<CompareResult>(`${clean(server)}/compare-json`, jsonPost({ image_b64: imageB64, road_only: roadOnly })),
};
