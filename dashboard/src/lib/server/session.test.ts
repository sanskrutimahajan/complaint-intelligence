// @vitest-environment node
// The desk's own server: how it sets, checks and clears the session cookies (ADR 010).
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { POST as login } from "@/app/api/auth/login/route";
import { POST as logout } from "@/app/api/auth/logout/route";
import { GET as get, POST as post } from "@/app/api/[...path]/route";
import { csrfOk, readCookie } from "./session";

const SITE = "http://desk.test";
const TOKEN = "api.jwt.token";

function req(path: string, init: { method?: string; body?: unknown; cookie?: string; origin?: string | null; csrf?: string } = {}) {
  const headers = new Headers({ host: "desk.test", "content-type": "application/json" });
  if (init.origin !== null) headers.set("origin", init.origin ?? SITE);
  if (init.cookie) headers.set("cookie", init.cookie);
  if (init.csrf) headers.set("x-csrf-token", init.csrf);
  return new Request(`${SITE}${path}`, { method: init.method ?? "POST", headers, body: init.body === undefined ? undefined : JSON.stringify(init.body) });
}

const params = (...path: string[]) => ({ params: Promise.resolve({ path }) });
const setCookies = (res: Response) => res.headers.getSetCookie();

let api: ReturnType<typeof vi.fn>;
beforeEach(() => {
  process.env.API_URL = "http://api.test";
  api = vi.fn(async () => Response.json({}));
  vi.stubGlobal("fetch", api);
});
afterEach(() => vi.unstubAllGlobals());

describe("sign-in", () => {
  it("puts the token in an httpOnly, SameSite=Strict cookie and never in the body", async () => {
    api.mockResolvedValueOnce(
      Response.json({ access_token: TOKEN, token_type: "bearer", expires_in: 1800, user: { username: "supervisor", role: "supervisor" } }),
    );
    const res = await login(req("/api/auth/login", { body: { username: "supervisor", password: "pw-123456789012" } }));
    expect(res.status).toBe(200);
    const body = await res.json();
    expect(JSON.stringify(body)).not.toContain(TOKEN);
    expect(body.user.role).toBe("supervisor");

    const [session, csrf] = setCookies(res);
    expect(session).toMatch(new RegExp(`^cd_session=${TOKEN.replace(/\./g, "\\.")};`));
    expect(session).toContain("HttpOnly");
    expect(session).toContain("SameSite=Strict");
    expect(session).toContain("Max-Age=1800");
    expect(csrf).toMatch(/^cd_csrf=[\w-]{20,};/);
    expect(csrf).not.toContain("HttpOnly"); // the page must read it to echo it back

    // the API got a form-encoded OAuth2 password request
    const [url, init] = api.mock.calls[0];
    expect(url).toBe("http://api.test/auth/token");
    expect(String(init.body)).toBe("username=supervisor&password=pw-123456789012");
  });

  it("passes the API's refusal through and sets no cookie", async () => {
    api.mockResolvedValueOnce(Response.json({ detail: "Too many sign-in attempts. Try again in 5 minutes." }, { status: 429 }));
    const res = await login(req("/api/auth/login", { body: { username: "a", password: "b" } }));
    expect(res.status).toBe(429);
    expect((await res.json()).detail).toMatch(/Too many/);
    expect(setCookies(res)).toEqual([]);
  });

  it("refuses sign-in posted from another site", async () => {
    const res = await login(req("/api/auth/login", { body: { username: "a", password: "b" }, origin: "https://evil.example" }));
    expect(res.status).toBe(403);
    expect(api).not.toHaveBeenCalled();
  });

  it("marks cookies Secure over HTTPS", async () => {
    api.mockResolvedValueOnce(Response.json({ access_token: TOKEN, expires_in: 60, user: {} }));
    const r = new Request("https://desk.test/api/auth/login", {
      method: "POST",
      headers: { host: "desk.test", origin: "https://desk.test" },
      body: JSON.stringify({ username: "a", password: "b" }),
    });
    expect(setCookies(await login(r)).every((c) => c.includes("Secure"))).toBe(true);
  });
});

describe("forwarding to the API", () => {
  const cookie = `cd_session=${TOKEN}; cd_csrf=csrf-abc`;

  it("adds the bearer token from the cookie on reads", async () => {
    await get(req("/api/queue?limit=5", { method: "GET", cookie }), params("queue"));
    const [url, init] = api.mock.calls[0];
    expect(url).toBe("http://api.test/queue?limit=5");
    expect(new Headers(init.headers).get("authorization")).toBe(`Bearer ${TOKEN}`);
  });

  it("needs the CSRF header to match the cookie for anything that changes data", async () => {
    const body = { final_product: "Mortgage" };
    for (const bad of [{}, { csrf: "wrong" }, { csrf: "csrf-abc", origin: "https://evil.example" }, { csrf: "csrf-abc", origin: null }]) {
      const res = await post(req("/api/review/1", { body, cookie, ...bad }), params("review", "1"));
      expect(res.status).toBe(403);
    }
    expect(api).not.toHaveBeenCalled();
    const ok = await post(req("/api/review/1", { body, cookie, csrf: "csrf-abc" }), params("review", "1"));
    expect(ok.status).toBe(200);
    expect(api).toHaveBeenCalledTimes(1);
  });

  it("clears the cookies when the API says the session is over", async () => {
    api.mockResolvedValueOnce(Response.json({ detail: "Sign in to continue." }, { status: 401 }));
    const res = await get(req("/api/queue", { method: "GET", cookie }), params("queue"));
    expect(res.status).toBe(401);
    expect(setCookies(res).every((c) => c.includes("Max-Age=0"))).toBe(true);
  });

  it("says how to start the API when it can't be reached", async () => {
    api.mockRejectedValueOnce(new TypeError("fetch failed"));
    const res = await get(req("/api/queue", { method: "GET", cookie }), params("queue"));
    expect(res.status).toBe(502);
    expect((await res.json()).detail).toBe("Can't reach the routing service at http://api.test. Start it with `make serve`.");
  });
});

describe("sign-out", () => {
  it("ends the session on the API, then clears both cookies", async () => {
    const res = await logout(req("/api/auth/logout", { cookie: `cd_session=${TOKEN}; cd_csrf=c1`, csrf: "c1" }));
    expect(res.status).toBe(200);
    const [url, init] = api.mock.calls[0];
    expect(url).toBe("http://api.test/auth/logout");
    expect(new Headers(init.headers).get("authorization")).toBe(`Bearer ${TOKEN}`);
    const cleared = setCookies(res);
    expect(cleared.map((c) => c.split("=")[0])).toEqual(["cd_session", "cd_csrf"]);
    expect(cleared.every((c) => c.includes("Max-Age=0"))).toBe(true);
  });

  it("can't be triggered by another site (no CSRF token)", async () => {
    const res = await logout(req("/api/auth/logout", { cookie: `cd_session=${TOKEN}; cd_csrf=c1`, origin: "https://evil.example", csrf: "c1" }));
    expect(res.status).toBe(403);
    expect(api).not.toHaveBeenCalled();
  });
});

describe("helpers", () => {
  it("reads cookies and compares CSRF tokens", () => {
    const r = req("/x", { cookie: "a=1; cd_csrf=tok%3D; b=2", csrf: "tok=" });
    expect(readCookie(r, "cd_csrf")).toBe("tok=");
    expect(csrfOk(r)).toBe(true);
  });
});
