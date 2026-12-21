// Sign out: end the session on the API (so the token stops working at once), then clear the cookies.
import { SESSION_COOKIE, callApi, clearedCookies, clientAddress, csrfOk, isSecure, readCookie, withCookies } from "@/lib/server/session";

export async function POST(req: Request) {
  if (!csrfOk(req)) return Response.json({ detail: "This request didn't come from the desk." }, { status: 403 });
  const token = readCookie(req, SESSION_COOKIE);
  if (token) await callApi("/auth/logout", { method: "POST", token, client: clientAddress(req) });
  return withCookies(Response.json({ signed_out: true }), clearedCookies(isSecure(req)));
}
