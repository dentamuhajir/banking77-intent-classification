// Alamat backend FastAPI. Ubah lewat NEXT_PUBLIC_API_BASE bila port berbeda.
export const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "http://127.0.0.1:8000";

export type Classification = {
  prediction_id: number;
  intent: string;
  model_version: string;
  pipeline_latency_ms: number;
};

export type HistoryItem = {
  id: number;
  input_text: string;
  predicted_intent: string;
  model_version: string;
  pipeline_latency_ms: number;
  created_at: string;
};

export type HistoryPage = { total: number; limit: number; offset: number; items: HistoryItem[] };

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, { cache: "no-store", ...init });
  } catch {
    throw new Error(`Backend tidak dapat dihubungi di ${API_BASE}. Pastikan uvicorn berjalan.`);
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(describeError(response.status, body));
  }
  return body as T;
}

function describeError(status: number, body: unknown): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (status === 422 && Array.isArray(detail)) {
    const msg = (detail[0] as { msg?: string } | undefined)?.msg ?? "Input tidak valid.";
    return msg.replace(/^Value error, /, "");
  }
  if (status === 503) return "Model belum siap. Periksa status backend di /health.";
  if (typeof detail === "string") return detail;
  return `Permintaan gagal (HTTP ${status}).`;
}

export const classify = (text: string) =>
  request<Classification>("/api/v1/classify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });

export const listPredictions = (limit: number, offset: number) =>
  request<HistoryPage>(`/api/v1/predictions?limit=${limit}&offset=${offset}`);

export const getMetrics = () => request<Record<string, any>>("/api/v1/model/metrics");
