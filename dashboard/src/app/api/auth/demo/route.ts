// Public demo: "Try as analyst / supervisor / auditor". The API allows this only when DEMO_MODE is on.
import { callApi, clientAddress, sameOrigin, startSession } from "@/lib/server/session";

export async function POST(req: Request) {
  if (!sameOrigin(req)) return Response.json({ detail: "Sign in from the desk itself." }, { status: 403 });
  const { role } = (await req.json().catch(() => ({}))) as { role?: string };
  const res = await callApi("/auth/demo", {
    method: "POST",
    body: JSON.stringify({ role }),
    headers: { "content-type": "application/json" },
    client: clientAddress(req),
  });
  return startSession(req, res);
}
