"use client";

import { useState } from "react";
import { type Api, ApiError, api as defaultApi } from "@/lib/api";
import type { PreviewResult } from "@/lib/types";
import { flagLabel, formatConfidence, formatDay, whyHere } from "@/lib/desk";
import examples from "@/data/examples.json";
import { RedactedText, redactionSummary } from "./RedactedText";

/** Paste a complaint and see where the router would send it, and why. Uses the same model and rules as live
 * traffic, but stores nothing: live complaints only arrive from the intake service (ADR 010). */
export function RouteForm({ client = defaultApi }: { client?: Api }) {
  const [text, setText] = useState("");
  const [received, setReceived] = useState("");
  const [result, setResult] = useState<PreviewResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (text.trim().length < 20) {
      setError("The complaint needs at least 20 characters of text.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      setResult(await client.preview(text.trim(), received || undefined));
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
            <label htmlFor="route-date" className="label">
              Date received <span className="font-normal text-ink-muted">(optional)</span>
            </label>
            <input id="route-date" type="date" className="field" value={received} onChange={(e) => setReceived(e.target.value)} />
          </div>
        </div>
        {error && (
          <p role="alert" className="mt-3 text-sm font-semibold text-overdue">
            {error.split("`").map((p, i) => (i % 2 ? <code key={i}>{p}</code> : p))}
          </p>
        )}
        <button type="submit" className="btn btn-primary mt-4" disabled={busy}>
          See where it goes
        </button>
      </form>

      <section className="panel p-5" aria-live="polite" aria-labelledby="route-result">
        <h2 id="route-result" className="text-base font-semibold">
          Result
        </h2>
        {!result ? (
          <p className="mt-2 text-ink-muted">Paste a complaint to see the product, confidence, flags and where it would go.</p>
        ) : (
          <dl className="mt-3 space-y-3">
            <div>
              <dt className="text-sm text-ink-muted">Where it would go</dt>
              <dd className="font-semibold">
                {result.action === "auto_route" ? `Straight to ${result.product}, without review` : `Sent to review: ${whyHere(result).replace(/^./, (c) => c.toLowerCase())}`}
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
              <dt className="text-sm text-ink-muted">Response would be due</dt>
              <dd>{formatDay(result.due_date)}</dd>
            </div>
            <div>
              <dt className="text-sm text-ink-muted">What the service would keep</dt>
              <dd>
                <p className="text-sm">{redactionSummary(result.redacted) ?? "No personal details found."}</p>
                <p className="mt-1 max-h-48 overflow-y-auto rounded-[6px] border border-rule-soft bg-paper p-3 font-serif text-[15px] leading-[1.55]" data-testid="redacted-text">
                  <RedactedText text={result.redacted_text} />
                </p>
              </dd>
            </div>
            <p className="text-sm text-ink-muted">Nothing was saved. This complaint is not in the queue or the audit log.</p>
          </dl>
        )}
      </section>
    </div>
  );
}
