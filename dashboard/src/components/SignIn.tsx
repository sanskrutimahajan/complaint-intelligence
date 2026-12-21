"use client";

import { useEffect, useState } from "react";
import { useSearchParams } from "next/navigation";
import { type Api, ApiError, api as defaultApi } from "@/lib/api";
import type { AuthOptions, Me, Role } from "@/lib/types";

const ROLE_HINT: Record<Role, string> = {
  analyst: "Works the review queue",
  supervisor: "Queue, statistics and audit log",
  auditor: "Read-only: audit log and access log",
};

/** Where to go after signing in: the page asked for, if it's one of ours, else the role's home page. */
export function landingPage(user: Pick<Me, "role">, next: string | null): string {
  if (next && next.startsWith("/") && !next.startsWith("//") && !next.startsWith("/login")) return next;
  return user.role === "auditor" ? "/audit" : "/";
}

export function SignIn({ client = defaultApi, go = (href: string) => window.location.assign(href) }: { client?: Api; go?: (href: string) => void }) {
  const next = useSearchParams().get("next");
  const [options, setOptions] = useState<AuthOptions | null>(null);
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    client.authOptions().then(setOptions).catch(() => setOptions({ demo_mode: false, demo_roles: [] }));
  }, [client]);

  async function attempt(call: () => Promise<{ user: Pick<Me, "role"> }>) {
    setBusy(true);
    setError(null);
    try {
      const { user } = await call();
      go(landingPage(user, next));
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
      setBusy(false);
    }
  }

  return (
    <div className="mx-auto max-w-md">
      <h1 className="text-2xl font-semibold">Sign in</h1>
      <p className="mt-1 mb-5 text-ink-muted">Accounts are set up by an administrator. Sessions are short, so you may be asked to sign in again.</p>

      {options?.demo_mode && (
        <section className="panel mb-5 p-5" aria-labelledby="demo-heading">
          <h2 id="demo-heading" className="text-base font-semibold">
            Try the demo
          </h2>
          <p className="mt-1 mb-3 text-sm text-ink-muted">Sign in as a demo user. The demo data resets regularly.</p>
          <div className="flex flex-wrap gap-2">
            {options.demo_roles.map((role) => (
              <button key={role} type="button" className="btn btn-secondary" disabled={busy} title={ROLE_HINT[role]} onClick={() => void attempt(() => client.demo(role))}>
                Try as {role}
              </button>
            ))}
          </div>
        </section>
      )}

      <form
        className="panel p-5"
        aria-label="Sign in with your account"
        onSubmit={(e) => {
          e.preventDefault();
          if (!username.trim() || !password) {
            setError("Enter your username and password.");
            return;
          }
          void attempt(() => client.signIn(username.trim(), password));
        }}
      >
        <label htmlFor="username" className="label">
          Username
        </label>
        <input id="username" className="field" autoComplete="username" value={username} onChange={(e) => setUsername(e.target.value)} />
        <label htmlFor="password" className="label mt-3">
          Password
        </label>
        <input id="password" type="password" className="field" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} />
        {error && (
          <p role="alert" className="mt-3 text-sm font-semibold text-overdue">
            {error.split("`").map((p, i) => (i % 2 ? <code key={i}>{p}</code> : p))}
          </p>
        )}
        <button type="submit" className="btn btn-primary mt-4" disabled={busy}>
          Sign in
        </button>
      </form>
    </div>
  );
}
