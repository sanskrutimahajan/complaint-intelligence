import Link from "next/link";
import type { Decision } from "@/lib/types";
import { actionLabel, formatConfidence, formatWhen, outcomeView, retentionNote } from "@/lib/desk";

const OUTCOME_TONE = {
  cleared: "font-semibold text-cleared",
  soon: "font-semibold text-due-soon-text",
  overdue: "font-semibold text-overdue",
  plain: "",
};

/** ``queueLinks``: link waiting complaints to the review queue (off for roles that can't open it). */
export function AuditTable({ rows, loading, timeZone, queueLinks = true }: { rows: Decision[]; loading?: boolean; timeZone?: string; queueLinks?: boolean }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[760px] border-collapse text-sm">
        <thead>
          <tr className="border-b border-rule text-left text-ink-muted">
            <th scope="col" className="px-5 py-2 font-semibold">When</th>
            <th scope="col" className="px-3 py-2 font-semibold">Complaint</th>
            <th scope="col" className="px-3 py-2 font-semibold">Model said</th>
            <th scope="col" className="px-3 py-2 font-semibold">Action</th>
            <th scope="col" className="px-5 py-2 font-semibold">Outcome</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((d) => {
            const o = outcomeView(d);
            return (
              <tr key={d.id} className="border-b border-rule-soft align-top" data-testid="audit-row">
                <td className="whitespace-nowrap px-5 py-2.5">{formatWhen(d.created_at, timeZone)}</td>
                <td className="px-3 py-2.5">
                  {queueLinks && d.status === "pending_review" ? (
                    <Link href={`/?id=${encodeURIComponent(d.complaint_id)}`} className="font-semibold underline">
                      #{d.complaint_id}
                    </Link>
                  ) : (
                    <span className="font-semibold">#{d.complaint_id}</span>
                  )}
                  {d.channel && <span className="block text-sm text-ink-muted">Via {d.channel.toLowerCase()}</span>}
                  {d.text_deleted_at && (
                    <span className="block text-sm text-ink-muted" data-testid="retention-note">{retentionNote(d)}</span>
                  )}
                </td>
                <td className="px-3 py-2.5">
                  {d.product} <span className="text-ink-muted">· {formatConfidence(d.confidence)}</span>
                </td>
                <td className="px-3 py-2.5">{actionLabel(d.action)}</td>
                <td className="px-5 py-2.5">
                  <span className={OUTCOME_TONE[o.tone]}>{o.word}</span>
                  {o.rest}
                </td>
              </tr>
            );
          })}
          {loading &&
            Array.from({ length: 4 }, (_, i) => (
              <tr key={`p${i}`} className="border-b border-rule-soft" aria-hidden="true">
                {[28, 20, 40, 24, 36].map((w, j) => (
                  <td key={j} className="px-3 py-4 first:px-5">
                    <div className="placeholder-bar" style={{ width: `${w * 4}px` }} />
                  </td>
                ))}
              </tr>
            ))}
        </tbody>
      </table>
    </div>
  );
}
