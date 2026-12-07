import { Platform } from 'react-native';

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
};
export type PredictResult = ModelResult & {
  road_only: boolean;
  road_trained: boolean;
  interpretation: string[];
  road_view: string | null;
  road_fraction: number | null;
};
export type CompareResult = {
  road_only: boolean;
  road_trained: boolean;
  interpretation: string[];
  road_view: string | null;
  predictions: ModelResult[];
};

const TIMEOUT_MS = 180_000; // the first request loads the models on the PC

function clean(url: string) {
  return url.trim().replace(/\/+$/, '');
}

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
      throw new Error(detail);
    }
    return (await res.json()) as T;
  } catch (e: any) {
    if (e?.name === 'AbortError') throw new Error('Le serveur ne répond pas (délai dépassé).');
    if (e instanceof TypeError)
      throw new Error("Serveur injoignable. Vérifiez l'adresse, le Wi-Fi et que l'API tourne sur le PC.");
    throw e;
  } finally {
    clearTimeout(timer);
  }
}

async function imageForm(uri: string, mimeType: string | undefined, fields: Record<string, string>) {
  const form = new FormData();
  const type = mimeType ?? 'image/jpeg';
  const name = type.includes('png') ? 'photo.png' : 'photo.jpg';
  if (Platform.OS === 'web') {
    form.append('image', await (await fetch(uri)).blob(), name);
  } else {
    form.append('image', { uri, name, type } as any);
  }
  Object.entries(fields).forEach(([k, v]) => form.append(k, v));
  return form;
}

export const api = {
  health: (server: string) => call<Health>(`${clean(server)}/health`, undefined, 8_000),
  predict: async (server: string, uri: string, mime: string | undefined, model: string | null, roadOnly: boolean) =>
    call<PredictResult>(`${clean(server)}/predict`, {
      method: 'POST',
      body: await imageForm(uri, mime, { road_only: String(roadOnly), ...(model ? { model } : {}) }),
    }),
  compare: async (server: string, uri: string, mime: string | undefined, roadOnly: boolean) =>
    call<CompareResult>(`${clean(server)}/compare`, {
      method: 'POST',
      body: await imageForm(uri, mime, { road_only: String(roadOnly) }),
    }),
};
