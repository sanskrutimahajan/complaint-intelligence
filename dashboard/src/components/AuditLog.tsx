"use client";

import { useEffect, useState } from "react";
import { type Api, type AuditFilters, ApiError, api as defaultApi } from "@/lib/api";
import type { Correction, Decision } from "@/lib/types";
import { AuditTable } from "./AuditTable";
import { CorrectionsTable } from "./CorrectionsTable";
import { ErrorPanel } from "./ErrorPanel";
import { CHANNELS } from "@/lib/desk";
import { useSession } from "./Session";

const PAGE = 25;

export function AuditLog({ client = defaultApi }: { client?: Api }) {
  const [filters, setFilters] = useState<AuditFilters>({});
  const [rows, setRows] = useState<Decision[]>([]);
  const [total, setTotal] = useState<number | null>(null);
  const [loading, setLoading] = useState(true);
  const [products, setProducts] = useState<string[]>([]);
  const [corrections, setCorrections] = useState<Correction[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const { me, can } = useSession();

  const fail = (e: unknown) => setError(e instanceof ApiError ? e.message : String(e));

  useEffect(() => {
    Promise.all([client.products(), client.corrections()])
      .then(([p, c]) => {
        setProducts(p);
        setCorrections(c);
      })
      .catch(fail);
  }, [client]);

  // A filter change starts the list again from the newest decision.
  useEffect(() => {
    let live = true;
    client
      .audit(filters, PAGE, 0)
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

  function update(key: keyof AuditFilters, value: string) {
    setLoading(true);
    setRows([]);
    setFilters((f) => ({ ...f, [key]: value || undefined }));
  }

  async function loadMore() {
    setLoading(true);
    try {
      const page = await client.audit(filters, PAGE, rows.length);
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
      <h1 className="text-2xl font-semibold">Audit log</h1>
      <p className="mt-1 mb-5 text-ink-muted">Decisions are never edited. A review adds to the record.</p>

      <div className="grid items-start gap-5 desk:grid-cols-[minmax(0,2.2fr)_minmax(0,1fr)]">
        <section className="panel" aria-label="Decisions">
          <div className="flex flex-wrap items-end gap-3 border-b border-rule px-5 py-3">
            <Filter id="action" label="Action" value={filters.action} onChange={(v) => update("action", v)}
              options={[["", "All actions"], ["human_review", "Sent to review"], ["auto_route", "Routed without review"]]} />
            <Filter id="outcome" label="Outcome" value={filters.outcome} onChange={(v) => update("outcome", v)}
              options={[["", "All outcomes"], ["confirmed", "Confirmed"], ["corrected", "Corrected"], ["waiting", "Waiting"], ["routed", "No review needed"]]} />
            <Filter id="product" label="Product" value={filters.product} onChange={(v) => update("product", v)} wide
              options={[["", "All products"], ...products.map((p) => [p, p] as [string, string])]} />
            <Filter id="channel" label="Channel" value={filters.channel} onChange={(v) => update("channel", v)}
              options={[["", "All channels"], ...CHANNELS.map((c) => [c, c] as [string, string])]} />
            <a href={client.auditCsvUrl(filters)} className="btn btn-secondary ml-auto inline-flex items-center" download>
              Download CSV
            </a>
          </div>

          <AuditTable rows={rows} loading={loading} queueLinks={!me || can("queue")} />

          <div className="flex flex-wrap items-center gap-3 px-5 py-3 text-sm text-ink-muted">
            {total === 0 && !loading && <span>No decisions match these filters.</span>}
            {total !== null && total > 0 && (
              <span>
                Showing {rows.length} of {total}.
              </span>
            )}
            {total !== null && rows.length < total && (
              <button type="button" className="btn btn-secondary" onClick={() => void loadMore()} disabled={loading}>
                Load more
              </button>
            )}
          </div>
        </section>

        {corrections && <CorrectionsTable rows={corrections} />}
      </div>
    </div>
  );
}

function Filter(props: {
  id: string;
  label: string;
  value?: string;
  options: [string, string][];
  onChange: (v: string) => void;
  wide?: boolean;
}) {
  return (
    <div className={props.wide ? "w-72" : "w-48"}>
      <label htmlFor={`audit-${props.id}`} className="label">
        {props.label}
      </label>
      <select id={`audit-${props.id}`} className="field" value={props.value ?? ""} onChange={(e) => props.onChange(e.target.value)}>
        {props.options.map(([v, l]) => (
          <option key={v} value={v}>
            {l}
          </option>
        ))}
      </select>
    </div>
  );
}
