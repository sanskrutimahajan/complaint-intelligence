"use client";

import { useState } from "react";
import type { Decision } from "@/lib/types";
import { filterQueue, formatConfidence, responseText, toneClass, type QueueFilter, whyHere } from "@/lib/desk";

export const PAGE_SIZE = 8;

interface Props {
  items: Decision[] | null; // null while loading
  selectedId: number | null;
  leavingIds?: Set<number>;
  onSelect: (id: number) => void;
}

const FILTERS: { value: QueueFilter; label: string }[] = [
  { value: "all", label: "All waiting" },
  { value: "risk", label: "Risk flags only" },
  { value: "overdue", label: "Overdue only" },
];

export function QueueTable({ items, selectedId, leavingIds, onSelect }: Props) {
  const [filter, setFilter] = useState<QueueFilter>("all");
  const [showAll, setShowAll] = useState(false);
  const rows = items ? filterQueue(items, filter) : [];
  // Keep the selected complaint visible even when it sits below the first page.
  const selectedIndex = rows.findIndex((d) => d.id === selectedId);
  const visibleCount = showAll ? rows.length : Math.max(PAGE_SIZE, selectedIndex + 1);
  const visible = rows.slice(0, visibleCount);

  return (
    <section className="panel" aria-labelledby="queue-heading">
      <div className="flex flex-wrap items-end justify-between gap-3 border-b border-rule px-5 py-3">
        <h2 id="queue-heading" className="text-base font-semibold">
          Waiting for review
        </h2>
        <div className="w-52">
          <label htmlFor="queue-filter" className="label">
            Show
          </label>
          <select id="queue-filter" className="field" value={filter} onChange={(e) => setFilter(e.target.value as QueueFilter)}>
            {FILTERS.map((f) => (
              <option key={f.value} value={f.value}>
                {f.label}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full min-w-[640px] border-collapse text-sm">
          <thead>
            <tr className="border-b border-rule text-left text-ink-muted">
              <th scope="col" className="px-5 py-2 font-semibold">Complaint</th>
              <th scope="col" className="px-3 py-2 font-semibold">Response</th>
              <th scope="col" className="px-3 py-2 text-right font-semibold">Confidence</th>
              <th scope="col" className="px-5 py-2 font-semibold">Why it&apos;s here</th>
            </tr>
          </thead>
          <tbody>
            {items === null &&
              Array.from({ length: 6 }, (_, i) => (
                <tr key={i} className="border-b border-rule-soft" aria-hidden="true" data-testid="placeholder-row">
                  <td className="px-5 py-4"><div className="placeholder-bar w-28" /><div className="placeholder-bar mt-2 w-40" /></td>
                  <td className="px-3 py-4"><div className="placeholder-bar w-20" /></td>
                  <td className="px-3 py-4"><div className="placeholder-bar ml-auto w-10" /></td>
                  <td className="px-5 py-4"><div className="placeholder-bar w-36" /></td>
                </tr>
              ))}
            {visible.map((d) => {
              const selected = d.id === selectedId;
              const response = responseText(d.days_left);
              return (
                <tr
                  key={d.id}
                  onClick={() => onSelect(d.id)}
                  aria-selected={selected}
                  data-testid="queue-row"
                  className={
                    "cursor-pointer border-b border-rule-soft align-top hover:bg-paper/60 " +
                    (selected ? "bg-selected shadow-[inset_4px_0_0_var(--color-ink)] hover:bg-selected " : "") +
                    (leavingIds?.has(d.id) ? "row-leaving" : "")
                  }
                >
                  <td className="px-5 py-2.5">
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onSelect(d.id);
                      }}
                      aria-current={selected ? "true" : undefined}
                      className="min-h-11 text-left"
                    >
                      <span className="block font-semibold">#{d.complaint_id}</span>
                      <span className="block text-ink-muted">{d.product}</span>
                      {d.channel && <span className="block text-sm text-ink-muted">Via {d.channel.toLowerCase()}</span>}
                    </button>
                  </td>
                  <td className={`whitespace-nowrap px-3 py-3 ${toneClass[response.tone]}`}>{response.text}</td>
                  <td className="px-3 py-3 text-right">{formatConfidence(d.confidence)}</td>
                  <td className="px-5 py-3">{whyHere(d)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {items !== null && rows.length === 0 && (
        <p className="px-5 py-6 text-ink-muted">
          {items.length === 0 ? "No complaints waiting for review." : "No complaints match this filter."}
        </p>
      )}
      {rows.length > 0 && (
        <p className="px-5 py-3 text-sm text-ink-muted">
          {visible.length < rows.length ? (
            <>
              Showing {visible.length} of {rows.length}.{" "}
              <button type="button" className="min-h-11 font-semibold text-ink underline" onClick={() => setShowAll(true)}>
                Show all
              </button>
            </>
          ) : (
            <>
              Showing all {rows.length}.
              {showAll && rows.length > PAGE_SIZE && (
                <>
                  {" "}
                  <button type="button" className="min-h-11 font-semibold text-ink underline" onClick={() => setShowAll(false)}>
                    Show fewer
                  </button>
                </>
              )}
            </>
          )}
        </p>
      )}
    </section>
  );
}
