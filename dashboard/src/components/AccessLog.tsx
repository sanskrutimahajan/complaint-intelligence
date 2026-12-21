"use client";

import { useEffect, useState } from "react";
import { type AccessFilters, type Api, ApiError, api as defaultApi } from "@/lib/api";
import type { AccessEntry } from "@/lib/types";
import { formatWhen } from "@/lib/desk";
import { ErrorPanel } from "./ErrorPanel";

const PAGE = 50;

const EVENT_LABEL: Record<AccessEntry["event"], string> = {
  view_text: "Viewed complaint text",
  request: "Request",
  login: "Signed in",
  login_failed: "Sign-in failed",
  lockout: "Account locked",
  logout: "Signed out",
  retention: "Text deleted (retention)",
};

const ROLE_LABEL: Record<string, string> = { analyst: "Analyst", supervisor: "Supervisor", auditor: "Auditor", intake: "Intake service", system: "Retention job" };

/** Who did what: every view of complaint text, every refused request, and every sign-in. Auditors only. */
export function AccessLog({ client = defaultApi }: { client?: Api }) {
  const [filters, setFilters] = useState<AccessFilters>({});
  const [draft, setDraft] = useState({ username: "", complaint_id: "" });
  const [rows, setRows] = useState<AccessEntry[]>([]);
  const [total, setTotal] = useState<number | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const fail = (e: unknown) => setError(e instanceof ApiError ? e.message : String(e));

  useEffect(() => {
    let live = true;
    client
      .accessLog(filters, PAGE, 0)
      .then((page) => {
        if (!live) return;
        setRows(page.items);
        setTotal(page.total);
        setLoading(false);
      })
      .catch(fail);
    return () => {
      live = false;
    };
  }, [client, filters]);

  function apply(next: AccessFilters) {
    setLoading(true);
    setRows([]);
    setFilters(next);
  }

  async function loadMore() {
    setLoading(true);
    try {
      const page = await client.accessLog(filters, PAGE, rows.length);
      setRows((r) => [...r, ...page.items]);
      setTotal(page.total);
    } catch (e) {
      fail(e);
    } finally {
      setLoading(false);
    }
  }

  if (error) return <ErrorPanel message={error} />;

  return (
    <div>
      <h1 className="text-2xl font-semibold">Access log</h1>
      <p className="mt-1 mb-5 text-ink-muted">
        Every view of complaint text, every refused request, and every sign-in, newest first. Nothing here can be edited.
      </p>

      <section className="panel" aria-label="Access log entries">
        <form
          className="flex flex-wrap items-end gap-3 border-b border-rule px-5 py-3"
          onSubmit={(e) => {
            e.preventDefault();
            apply({ ...filters, username: draft.username.trim() || undefined, complaint_id: draft.complaint_id.trim().replace(/^#/, "") || undefined });
          }}
        >
          <Select id="event" label="What" value={filters.event} onChange={(v) => apply({ ...filters, event: v || undefined })}
            options={[["", "Everything"], ...Object.entries(EVENT_LABEL)] as [string, string][]} />
          <Select id="allowed" label="Result" value={filters.allowed} onChange={(v) => apply({ ...filters, allowed: v || undefined })}
            options={[["", "Allowed and refused"], ["true", "Allowed"], ["false", "Refused"]]} />
          <div className="w-44">
            <label htmlFor="access-username" className="label">Username</label>
            <input id="access-username" className="field" value={draft.username} onChange={(e) => setDraft((d) => ({ ...d, username: e.target.value }))} />
          </div>
          <div className="w-44">
            <label htmlFor="access-complaint" className="label">Complaint</label>
            <input id="access-complaint" className="field" inputMode="numeric" value={draft.complaint_id} placeholder="e.g. 15419805"
              onChange={(e) => setDraft((d) => ({ ...d, complaint_id: e.target.value }))} />
          </div>
          <button type="submit" className="btn btn-secondary">Apply</button>
        </form>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[860px] border-collapse text-sm">
            <thead>
              <tr className="border-b border-rule text-left text-ink-muted">
                <th scope="col" className="px-5 py-2 font-semibold">When</th>
                <th scope="col" className="px-3 py-2 font-semibold">Who</th>
                <th scope="col" className="px-3 py-2 font-semibold">What</th>
                <th scope="col" className="px-3 py-2 font-semibold">Complaint</th>
                <th scope="col" className="px-3 py-2 font-semibold">Result</th>
                <th scope="col" className="px-5 py-2 font-semibold">From</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id} className="border-b border-rule-soft align-top" data-testid="access-row">
                  <td className="whitespace-nowrap px-5 py-2.5">{formatWhen(r.at)}</td>
                  <td className="px-3 py-2.5">
                    {r.username ? (
                      <span className="font-semibold">{r.username}</span>
                    ) : r.role === "system" ? (
                      <span className="font-semibold">System</span>
                    ) : (
                      <span className="text-ink-muted">Not signed in</span>
                    )}
                    {r.role && <span className="block text-ink-muted">{ROLE_LABEL[r.role] ?? r.role}</span>}
                  </td>
                  <td className="px-3 py-2.5">
                    {EVENT_LABEL[r.event] ?? r.event}
                    {r.endpoint && <code className="block font-mono text-xs text-ink-muted">{r.endpoint}</code>}
                  </td>
                  <td className="px-3 py-2.5">
                    {r.complaint_id ? (
                      <button type="button" className="font-semibold underline" title="Show only this complaint"
                        onClick={() => { setDraft((d) => ({ ...d, complaint_id: r.complaint_id! })); apply({ ...filters, complaint_id: r.complaint_id! }); }}>
                        #{r.complaint_id}
                      </button>
                    ) : (
                      <span className="text-ink-muted">-</span>
                    )}
                  </td>
                  <td className="px-3 py-2.5">
                    {r.allowed ? "Allowed" : <span className="font-semibold text-overdue">Refused</span>}
                    {r.detail && <span className="block text-ink-muted">{r.detail}</span>}
                  </td>
                  <td className="px-5 py-2.5 font-mono text-xs text-ink-muted">{r.client ?? ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="flex flex-wrap items-center gap-3 px-5 py-3 text-sm text-ink-muted" role="status">
          {loading && rows.length === 0 && <span>Loading the access log.</span>}
          {total === 0 && !loading && <span>Nothing matches these filters.</span>}
          {total !== null && total > 0 && <span>Showing {rows.length} of {total}.</span>}
          {total !== null && rows.length < total && (
            <button type="button" className="btn btn-secondary" onClick={() => void loadMore()} disabled={loading}>
              Load more
            </button>
          )}
        </div>
      </section>
    </div>
  );
}

function Select(props: { id: string; label: string; value?: string; options: [string, string][]; onChange: (v: string) => void }) {
  return (
    <div className="w-52">
      <label htmlFor={`access-${props.id}`} className="label">{props.label}</label>
      <select id={`access-${props.id}`} className="field" value={props.value ?? ""} onChange={(e) => props.onChange(e.target.value)}>
        {props.options.map(([v, l]) => (
          <option key={v} value={v}>{l}</option>
        ))}
      </select>
    </div>
  );
}
