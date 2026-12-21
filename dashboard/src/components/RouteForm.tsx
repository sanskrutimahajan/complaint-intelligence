"use client";

import Link from "next/link";
import { useState } from "react";
import { type Api, ApiError, api as defaultApi } from "@/lib/api";
import type { RouteResult } from "@/lib/types";
import { CHANNELS, flagLabel, formatConfidence, formatDay, whyHere } from "@/lib/desk";
import examples from "@/data/examples.json";

/** Paste a complaint and see where the service sends it, and why. It goes through the same API as live traffic. */
export function RouteForm({ client = defaultApi }: { client?: Api }) {
  const [text, setText] = useState("");
  const [complaintId, setComplaintId] = useState("");
  const [received, setReceived] = useState("");
  const [result, setResult] = useState<RouteResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [channel, setChannel] = useState<string>("Web");

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (text.trim().length < 20) {
      setError("The complaint needs at least 20 characters of text.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const id = complaintId.trim() || `DESK-${crypto.randomUUID().slice(0, 8).toUpperCase()}`;
      setResult(await client.route(id, text.trim(), received || undefined, channel || undefined));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="grid items-start gap-5 desk:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
      <form onSubmit={submit} className="panel p-5" aria-label="Route a complaint">
        <p className="label">Try an example from the test set</p>
        <div className="mb-4 flex flex-wrap gap-2">
          {examples.map((ex) => (
            <button
              key={ex.kind}
              type="button"
              className="btn btn-secondary font-normal"
              title={ex.hint}
              onClick={() => {
                setText(ex.text);
                setComplaintId("");
                setResult(null);
              }}
            >
              {ex.label}
            </button>
          ))}
        </div>
        <label htmlFor="route-text" className="label">
          Complaint text
        </label>
        <textarea id="route-text" className="field min-h-56 font-serif text-[17px] leading-[1.6]" value={text} onChange={(e) => setText(e.target.value)} />
        <div className="mt-3 grid gap-3 sm:grid-cols-3">
          <div>
            <label htmlFor="route-id" className="label">
              Complaint ID <span className="font-normal text-ink-muted">(optional)</span>
            </label>
            <input id="route-id" className="field" value={complaintId} placeholder="Leave blank to create one" onChange={(e) => setComplaintId(e.target.value)} />
          </div>
          <div>
            <label htmlFor="route-date" className="label">
              Date received <span className="font-normal text-ink-muted">(optional)</span>
            </label>
            <input id="route-date" type="date" className="field" value={received} onChange={(e) => setReceived(e.target.value)} />
          </div>
          <div>
            <label htmlFor="route-channel" className="label">
              Submitted via
            </label>
            <select id="route-channel" className="field" value={channel} onChange={(e) => setChannel(e.target.value)}>
              <option value="">Not known</option>
              {CHANNELS.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>
        </div>
        {error && (
          <p role="alert" className="mt-3 text-sm font-semibold text-overdue">
            {error.split("`").map((p, i) => (i % 2 ? <code key={i}>{p}</code> : p))}
          </p>
        )}
        <button type="submit" className="btn btn-primary mt-4" disabled={busy}>
          Route complaint
        </button>
      </form>

      <section className="panel p-5" aria-live="polite" aria-labelledby="route-result">
        <h2 id="route-result" className="text-base font-semibold">
          Result
        </h2>
        {!result ? (
          <p className="mt-2 text-ink-muted">Route a complaint to see the product, confidence, flags and where it goes.</p>
        ) : (
          <dl className="mt-3 space-y-3">
            {result.duplicate && <p className="text-sm">Complaint #{result.complaint_id} was already routed. This is its existing decision.</p>}
            <div>
              <dt className="text-sm text-ink-muted">Where it went</dt>
              <dd className="font-semibold">
                {result.action === "auto_route" ? `Routed to ${result.product} without review` : `Sent to review: ${whyHere(result).replace(/^./, (c) => c.toLowerCase())}`}
              </dd>
            </div>
            <div>
              <dt className="text-sm text-ink-muted">Model&apos;s best guess</dt>
              <dd>
                {result.product}, confidence {formatConfidence(result.confidence)}
                {result.runner_up && <span className="text-ink-muted"> (next: {result.runner_up}, {formatConfidence(result.runner_up_confidence)})</span>}
              </dd>
            </div>
            <div>
              <dt className="text-sm text-ink-muted">Risk flags</dt>
              <dd>{result.risk_flags.length ? result.risk_flags.map(flagLabel).join(", ") : "None"}</dd>
            </div>
            <div>
              <dt className="text-sm text-ink-muted">Response due</dt>
              <dd>{formatDay(result.due_date)}</dd>
            </div>
            {result.action === "human_review" && (
              <Link href={`/?id=${encodeURIComponent(result.complaint_id)}`} className="inline-flex min-h-11 items-center font-semibold underline">
                Open it in the review queue
              </Link>
            )}
          </dl>
        )}
      </section>
    </div>
  );
}
