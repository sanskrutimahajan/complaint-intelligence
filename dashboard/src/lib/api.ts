// Every call the dashboard makes to the routing API, in one place. The browser calls the API directly
// (CORS on the API allows this dashboard's origin only).
import type { AuditPage, Correction, Decision, ModelInfo, RouteResult, Stats } from "./types";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/$/, "");
const TIMEOUT_MS = 8000;

/** A problem to show the analyst as-is: plain wording that says what to do next. */
export class ApiError extends Error {
  constructor(message: string, public status?: number) {
    super(message);
    this.name = "ApiError";
  }
}

export const unreachableMessage = (url = API_URL) =>
  `Can't reach the routing service at ${url}. Start it with \`make serve\`.`;

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, {
      ...init,
      headers: init?.body ? { "Content-Type": "application/json" } : undefined,
      signal: AbortSignal.timeout(TIMEOUT_MS),
      cache: "no-store",
    });
  } catch (e) {
    if (e instanceof DOMException && e.name === "TimeoutError") {
      throw new ApiError(
        `The routing service at ${API_URL} didn't answer within ${TIMEOUT_MS / 1000} seconds. ` +
          "Check that it's running (`make serve`) and try again.",
      );
    }
    throw new ApiError(unreachableMessage());
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* keep statusText */
    }
    throw new ApiError(detail, res.status);
  }
  return res.json() as Promise<T>;
}

export interface AuditFilters {
  action?: string;
  outcome?: string;
  product?: string;
  channel?: string;
}

function query(params: Record<string, string | number | undefined>): string {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== "") q.set(k, String(v));
  const s = q.toString();
  return s ? `?${s}` : "";
}

export const api = {
  queue: () => request<Decision[]>("/queue"),
  stats: () => request<Stats>("/stats"),
  products: () => request<string[]>("/products"),
  model: () => request<ModelInfo>("/model"),
  decision: (id: number) => request<Decision>(`/audit/${id}`),
  audit: (f: AuditFilters, limit: number, offset: number) =>
    request<AuditPage>(`/audit${query({ ...f, limit, offset })}`),
  auditCsvUrl: (f: AuditFilters) => `${API_URL}/audit${query({ ...f, format: "csv" })}`,
  corrections: () => request<Correction[]>("/audit/corrections"),
  review: (id: number, reviewer: string, finalProduct: string, note?: string) =>
    request<Decision>(`/review/${id}`, {
      method: "POST",
      body: JSON.stringify({ reviewer, final_product: finalProduct, note: note?.trim() || null }),
    }),
  route: (complaintId: string, text: string, dateReceived?: string, channel?: string) =>
    request<RouteResult>("/route", {
      method: "POST",
      body: JSON.stringify({ complaint_id: complaintId, text, date_received: dateReceived || null, channel: channel || null }),
    }),
};

export type Api = typeof api;
