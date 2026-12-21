// Every call the dashboard makes to the routing API, in one place. The browser never calls the API itself:
// it calls this dashboard's own server under /api, which adds the session token from an httpOnly cookie
// (see lib/server/session.ts and ADR 010). Requests that change data carry the CSRF token.
import type { AccessPage, AuditPage, AuthOptions, Correction, Decision, Me, ModelInfo, PreviewResult, Stats } from "./types";

const BASE = "/api";
const TIMEOUT_MS = 10000;
export const CSRF_COOKIE = "cd_csrf";

/** A problem to show the user as-is: plain wording that says what to do next. */
export class ApiError extends Error {
  constructor(message: string, public status?: number) {
    super(message);
    this.name = "ApiError";
  }
}

export const unreachableMessage = (url = "http://localhost:8000") =>
  `Can't reach the routing service at ${url}. Start it with \`make serve\`.`;

export function readCsrf(cookie = typeof document === "undefined" ? "" : document.cookie): string {
  for (const part of cookie.split(";")) {
    const [k, ...v] = part.trim().split("=");
    if (k === CSRF_COOKIE) return decodeURIComponent(v.join("="));
  }
  return "";
}

/** The session has ended (expired, signed out elsewhere): go to sign-in, then come back here. */
function toSignIn() {
  if (typeof window === "undefined" || window.location.pathname === "/login") return;
  const here = window.location.pathname + window.location.search;
  // A full page load on purpose: it drops everything the signed-out user had loaded in memory.
  // eslint-disable-next-line @next/next/no-location-assign-relative-destination
  window.location.assign(`/login${here === "/" ? "" : `?next=${encodeURIComponent(here)}`}`);
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  const post = init?.method === "POST";
  try {
    res = await fetch(`${BASE}${path}`, {
      ...init,
      headers: { ...(init?.body ? { "Content-Type": "application/json" } : {}), ...(post ? { "X-CSRF-Token": readCsrf() } : {}) },
      credentials: "same-origin",
      signal: AbortSignal.timeout(TIMEOUT_MS),
      cache: "no-store",
    });
  } catch (e) {
    if (e instanceof DOMException && e.name === "TimeoutError") {
      throw new ApiError(
        `The desk didn't get an answer within ${TIMEOUT_MS / 1000} seconds. Check that the routing service is running (\`make serve\`) and try again.`,
      );
    }
    throw new ApiError("Can't reach the desk's server. Check your connection and reload the page.");
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* keep statusText */
    }
    if (res.status === 401 && !path.startsWith("/auth/")) toSignIn();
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

export interface AccessFilters {
  event?: string;
  allowed?: string;
  username?: string;
  complaint_id?: string;
}

const post = (body?: unknown): RequestInit => ({ method: "POST", body: body === undefined ? undefined : JSON.stringify(body) });

export const api = {
  queue: () => request<Decision[]>("/queue"),
  stats: () => request<Stats>("/stats"),
  products: () => request<string[]>("/products"),
  model: () => request<ModelInfo>("/model"),
  decision: (id: number) => request<Decision>(`/audit/${id}`),
  audit: (f: AuditFilters, limit: number, offset: number) =>
    request<AuditPage>(`/audit${query({ ...f, limit, offset })}`),
  auditCsvUrl: (f: AuditFilters) => `${BASE}/audit${query({ ...f, format: "csv" })}`,
  corrections: () => request<Correction[]>("/audit/corrections"),
  accessLog: (f: AccessFilters, limit: number, offset: number) =>
    request<AccessPage>(`/access-log${query({ ...f, limit, offset })}`),
  /** The reviewer is whoever is signed in; the API takes it from the session, not from here. */
  review: (id: number, finalProduct: string, note?: string) =>
    request<Decision>(`/review/${id}`, post({ final_product: finalProduct, note: note?.trim() || null })),
  preview: (text: string, dateReceived?: string) =>
    request<PreviewResult>("/route/preview", post({ text, date_received: dateReceived || null })),
  me: () => request<Me>("/auth/me"),
  authOptions: () => request<AuthOptions>("/auth/options"),
  signIn: (username: string, password: string) => request<{ user: Me }>("/auth/login", post({ username, password })),
  demo: (role: string) => request<{ user: Me }>("/auth/demo", post({ role })),
  signOut: () => request<{ signed_out: boolean }>("/auth/logout", post()),
};

export type Api = typeof api;
