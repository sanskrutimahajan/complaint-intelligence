// Sign in with a username and password. The API answers with a token; it goes into an httpOnly cookie.
import { callApi, clientAddress, sameOrigin, startSession } from "@/lib/server/session";

export async function POST(req: Request) {
  if (!sameOrigin(req)) return Response.json({ detail: "Sign in from the desk itself." }, { status: 403 });
  const { username, password } = (await req.json().catch(() => ({}))) as { username?: string; password?: string };
  if (!username || !password) return Response.json({ detail: "Enter your username and password." }, { status: 400 });
  const form = new URLSearchParams({ username, password });
  const res = await callApi("/auth/token", { method: "POST", body: form, client: clientAddress(req) });
  return startSession(req, res);
}
