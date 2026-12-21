"use client";

import { useEffect, useState } from "react";
import { type Api, ApiError, api as defaultApi } from "@/lib/api";
import type { ModelInfo } from "@/lib/types";
import { flagLabel, formatDay } from "@/lib/desk";
import { ErrorPanel } from "./ErrorPanel";

const ADR_URL = "https://github.com/sanskrutimahajan/complaint-intelligence/tree/main/docs/decisions";

export function AboutModel({ client = defaultApi }: { client?: Api }) {
  const [m, setM] = useState<ModelInfo | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    client.model().then(setM).catch((e) => setError(e instanceof ApiError ? e.message : String(e)));
  }, [client]);

  if (error) return <ErrorPanel message={error} />;
  if (!m) return <div className="panel p-5"><div className="placeholder-bar w-64" /><div className="placeholder-bar mt-3 w-96" /></div>;

  const r = m.routing_rules;
  const targets = Object.entries(r.target_recall).map(([f, v]) => `${flagLabel(f)} ${Math.round(v * 100)}%`).join(", ");
  const cmp = m.comparison;
  const pick = cmp?.rows.find((row) => row.key === cmp.decision.model)?.name;

  return (
    <div className="grid gap-5 desk:grid-cols-2">
      <section className="panel p-5" aria-labelledby="in-use">
        <h2 id="in-use" className="text-base font-semibold">In use</h2>
        <p className="mt-2">
          <span className="font-semibold">{m.display_name}</span> v{m.version}, trained {formatDay(m.trained_at)}
          <span className="text-ink-muted"> · file {m.fingerprint}</span>
        </p>
        <p className="mt-1">
          {m.test_macro_f1 !== null ? `Test-set macro-F1 ${m.test_macro_f1.toFixed(3)}` : "Test-set score not recorded"}
          {m.test_accuracy !== null && `, accuracy ${(m.test_accuracy * 100).toFixed(1)}%`}.
        </p>
        <p className="mt-1 text-sm text-ink-muted">Scored on the newest complaints, never used for training or tuning.</p>
      </section>

      <section className="panel p-5" aria-labelledby="rules">
        <h2 id="rules" className="text-base font-semibold">Routing rules</h2>
        <ul className="mt-2 list-disc space-y-1.5 pl-5">
          <li>A complaint is routed without review only when the model&apos;s confidence is at least {r.min_confidence.toFixed(2)} and no risk flag is raised. Everything else goes to a reviewer.</li>
          {m.calibration && r.target_auto_route_accuracy != null && r.min_product_accuracy != null && (
            <li>
              Confidence is calibrated ({m.calibration.method}), so it reads as a chance of being right. The threshold is the lowest at which
              complaints routed without review were at least {Math.round(r.target_auto_route_accuracy * 100)}% right on held-out data, and
              every product at least {Math.round(r.min_product_accuracy * 100)}% right.
            </li>
          )}
          <li>Risk flags are tuned to catch a set share of true cases: {targets}. In production the bank&apos;s own records would set these, with the text model as a fallback.</li>
          <li>The response is due {r.response_days} days after the complaint is received.</li>
        </ul>
      </section>

      <section className="panel desk:col-span-2" aria-labelledby="comparison">
        <div className="border-b border-rule px-5 py-3">
          <h2 id="comparison" className="text-base font-semibold">Model comparison</h2>
          <p className="mt-1 text-sm text-ink-muted">All models are scored on the same 2,000 test complaints.</p>
        </div>
        {!cmp ? (
          <p className="px-5 py-4 text-ink-muted">No comparison yet. Run <code>make compare</code> on the API machine to fill this table.</p>
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[760px] border-collapse text-sm">
                <thead>
                  <tr className="border-b border-rule text-left text-ink-muted">
                    <th scope="col" className="px-5 py-2 font-semibold">Model</th>
                    <th scope="col" className="px-3 py-2 text-right font-semibold">Macro-F1</th>
                    <th scope="col" className="px-3 py-2 font-semibold">95% range</th>
                    <th scope="col" className="px-3 py-2 text-right font-semibold">p95 latency</th>
                    <th scope="col" className="px-3 py-2 font-semibold">Measured on</th>
                    <th scope="col" className="px-5 py-2 font-semibold">Within budget</th>
                  </tr>
                </thead>
                <tbody>
                  {cmp.rows.map((row) => (
                    <tr key={row.key} className="border-b border-rule-soft">
                      <td className="px-5 py-2.5">{row.name}</td>
                      <td className="px-3 py-2.5 text-right">{row.macro_f1 !== null ? row.macro_f1.toFixed(3) : "Pending"}</td>
                      <td className="px-3 py-2.5">{row.f1_ci ? `${row.f1_ci[0].toFixed(3)} to ${row.f1_ci[1].toFixed(3)}` : ""}</td>
                      <td className="px-3 py-2.5 text-right">{row.p95_ms !== null ? `${row.p95_ms.toFixed(1)} ms` : ""}</td>
                      <td className="px-3 py-2.5">{row.measured_on}</td>
                      <td className="px-5 py-2.5">{row.status !== "done" ? "" : row.eligible ? "Yes" : `No: ${row.why_not}`}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="px-5 py-3">
              <span className="font-semibold">Chosen for production:</span> {pick ?? "none yet"}.{" "}
              {cmp.decision.reason.replace(/^./, (c) => c.toUpperCase())}.
            </p>
          </>
        )}
      </section>

      <p className="desk:col-span-2">
        Every design choice is written up with its alternatives in the{" "}
        <a href={ADR_URL} className="font-semibold underline">decision records</a>.
      </p>
    </div>
  );
}
