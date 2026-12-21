// Server-only: the desk's sessions (ADR 010). Runs in Next.js route handlers, never in the browser.
//
// The API's session token lives in an httpOnly cookie, so page scripts can't read or leak it, and only this
// server sends it on to the API. Anything that changes data must also carry a CSRF token: a second cookie
// that page scripts CAN read and echo back in the X-CSRF-Token header. Another site can make the browser
// send our cookies (SameSite=Strict already blocks most of that), but it can't read our cookie to forge the
// header. The Origin header is checked too.
import { timingSafeEqual, randomBytes } from "node:crypto";

export const SESSION_COOKIE = "cd_session";
export const CSRF_COOKIE = "cd_csrf";
export const CSRF_HEADER = "x-csrf-token";

/** The routing API, as this server reaches it (not the browser). */
export const apiUrl = () => (process.env.API_URL || "http://localhost:8000").replace(/\/$/, "");

const TIMEOUT_MS = 8000;

export const unreachable = () => `Can't reach the routing service at ${apiUrl()}. Start it with \`make serve\`.`;

export interface CookieSpec {
  name: string;
  value: string;
  options: { httpOnly: boolean; sameSite: "strict"; secure: boolean; path: string; maxAge: number };
}

/** Cookies for a new session: the token (httpOnly) and a fresh CSRF token (readable by the page). */
export function sessionCookies(token: string, expiresIn: number, secure: boolean): CookieSpec[] {
  const base = { sameSite: "strict" as const, secure, path: "/", maxAge: expiresIn };
  return [
    { name: SESSION_COOKIE, value: token, options: { ...base, httpOnly: true } },
    { name: CSRF_COOKIE, value: randomBytes(24).toString("base64url"), options: { ...base, httpOnly: false } },
  ];
}

/** Cookies that end the session in the browser. */
export function clearedCookies(secure: boolean): CookieSpec[] {
  const base = { sameSite: "strict" as const, secure, path: "/", maxAge: 0 };
  return [
    { name: SESSION_COOKIE, value: "", options: { ...base, httpOnly: true } },
    { name: CSRF_COOKIE, value: "", options: { ...base, httpOnly: false } },
  ];
}

/** Secure cookies whenever the desk is served over HTTPS. */
export const isSecure = (req: Request) =>
  new URL(req.url).protocol === "https:" || req.headers.get("x-forwarded-proto") === "https";

export function readCookie(req: Request, name: string): string | undefined {
  for (const part of (req.headers.get("cookie") ?? "").split(";")) {
    const [k, ...v] = part.trim().split("=");
    if (k === name) return decodeURIComponent(v.join("="));
  }
  return undefined;
}

/** The request comes from this site: Origin (or, failing that, Referer) matches our own host. */
export function sameOrigin(req: Request): boolean {
  const own = new URL(req.url).host;
  const host = req.headers.get("x-forwarded-host") ?? req.headers.get("host") ?? own;
  const from = req.headers.get("origin") ?? req.headers.get("referer");
  if (!from) return false;
  try {
    return new URL(from).host === host;
  } catch {
    return false;
  }
}

function equal(a: string, b: string): boolean {
  const x = Buffer.from(a);
  const y = Buffer.from(b);
  return x.length === y.length && timingSafeEqual(x, y);
}

/** CSRF check for requests that change data: same origin, and the header matches the CSRF cookie. */
export function csrfOk(req: Request): boolean {
  const cookie = readCookie(req, CSRF_COOKIE);
  const header = req.headers.get(CSRF_HEADER);
  return sameOrigin(req) && !!cookie && !!header && equal(cookie, header);
}

/** The caller's address, passed to the API for its per-address sign-in limit. */
export const clientAddress = (req: Request) =>
  (req.headers.get("x-forwarded-for") ?? "").split(",")[0].trim() || req.headers.get("x-real-ip") || "local";

/** Call the API from this server. Network failures come back as a 502 with the "start the service" wording. */
export async function callApi(path: string, init: RequestInit & { token?: string; client?: string } = {}): Promise<Response> {
  const { token, client, headers, ...rest } = init;
  const h = new Headers(headers);
  if (token) h.set("authorization", `Bearer ${token}`);
  if (client) h.set("x-forwarded-for", client);
  try {
    return await fetch(`${apiUrl()}${path}`, { ...rest, headers: h, cache: "no-store", signal: AbortSignal.timeout(TIMEOUT_MS) });
  } catch {
    return Response.json({ detail: unreachable() }, { status: 502 });
  }
}

export function withCookies(res: Response, cookies: CookieSpec[]): Response {
  for (const c of cookies) {
    const o = c.options;
    res.headers.append(
      "set-cookie",
      `${c.name}=${encodeURIComponent(c.value)}; Path=${o.path}; Max-Age=${o.maxAge}; SameSite=Strict` +
        `${o.httpOnly ? "; HttpOnly" : ""}${o.secure ? "; Secure" : ""}`,
    );
  }
  return res;
}

/** Turn the API's sign-in answer into the browser's session: cookies set, token never in the body. */
export async function startSession(req: Request, apiRes: Response): Promise<Response> {
  const body = await apiRes.json().catch(() => ({ detail: "Sign-in failed." }));
  if (!apiRes.ok) return Response.json({ detail: body.detail ?? "Sign-in failed." }, { status: apiRes.status });
  return withCookies(Response.json({ user: body.user }), sessionCookies(body.access_token, body.expires_in, isSecure(req)));
}
