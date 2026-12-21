// Every other desk call goes through here to the routing API, with the session token from the httpOnly
// cookie. Requests that change data must pass the CSRF check. If the API says the session is over (401),
// the cookies are cleared so the page sends the user to sign in.
import { SESSION_COOKIE, callApi, clearedCookies, clientAddress, csrfOk, isSecure, readCookie, withCookies } from "@/lib/server/session";

const PASS_HEADERS = ["content-type", "content-disposition"];

async function forward(req: Request, params: Promise<{ path: string[] }>, method: "GET" | "POST") {
  if (method === "POST" && !csrfOk(req)) {
    return Response.json({ detail: "This request didn't come from the desk. Reload the page and try again." }, { status: 403 });
  }
  const { path } = await params;
  const search = new URL(req.url).search;
  const res = await callApi(`/${path.map(encodeURIComponent).join("/")}${search}`, {
    method,
    token: readCookie(req, SESSION_COOKIE),
    client: clientAddress(req),
    body: method === "POST" ? await req.text() : undefined,
    headers: method === "POST" ? { "content-type": "application/json" } : undefined,
  });
  const headers = new Headers();
  for (const h of PASS_HEADERS) {
    const v = res.headers.get(h);
    if (v) headers.set(h, v);
  }
  const out = new Response(res.body, { status: res.status, headers });
  return res.status === 401 ? withCookies(out, clearedCookies(isSecure(req))) : out;
}

export function GET(req: Request, ctx: { params: Promise<{ path: string[] }> }) {
  return forward(req, ctx.params, "GET");
}

export function POST(req: Request, ctx: { params: Promise<{ path: string[] }> }) {
  return forward(req, ctx.params, "POST");
}
