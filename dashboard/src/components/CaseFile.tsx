import type { Decision } from "@/lib/types";
import { flagLabel, flagSentence, formatConfidence, formatDay, lowConfidenceThreshold, retentionNote, responseText, toneClass } from "@/lib/desk";
import { RedactedText } from "./RedactedText";

/** The complaint itself and why it came to this reviewer. */
export function CaseFile({ decision: d }: { decision: Decision }) {
  const minConfidence = lowConfidenceThreshold(d);
  const response = responseText(d.days_left);
  const channel = d.channel ? ` via ${d.channel.toLowerCase()}` : "";
  return (
    <article aria-labelledby="case-heading">
      <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
        <h2 id="case-heading" className="text-xl font-semibold">
          Complaint #{d.complaint_id}
        </h2>
        <p className={toneClass[response.tone]}>
          {response.text}
          {d.due_date && <span className="font-normal text-ink-muted"> · response due {formatDay(d.due_date)}</span>}
        </p>
      </div>
      <p className="mt-1 text-sm text-ink-muted">
        {d.date_received ? `Received ${formatDay(d.date_received)}${channel}` : `Date received not given${channel}`}
      </p>
      {d.risk_flags.map((f) => (
        <p key={f} className="mt-1 text-sm">
          {flagSentence(f)}
        </p>
      ))}

      <div className="mt-5 max-w-[64ch] font-serif text-[18px] leading-[1.65] whitespace-pre-line" data-testid="complaint-text">
        {d.text ? (
          <RedactedText text={d.text} />
        ) : (
          <p className="font-sans text-base text-ink-muted">{retentionNote(d) ?? "The complaint text was not stored for this decision."}</p>
        )}
      </div>

      <h3 className="mt-6 mb-2 text-sm font-semibold">Why it came to you</h3>
      <div className="grid gap-3 sm:grid-cols-2">
        <div className="rounded-[6px] border border-panel-border p-3">
          <p className="text-sm text-ink-muted">Model&apos;s best guess</p>
          <p className="mt-1 font-semibold">{d.product}</p>
          <p className="text-sm">Confidence {formatConfidence(d.confidence)}</p>
          {d.runner_up && (
            <p className="mt-1 text-sm text-ink-muted">
              Next: {d.runner_up}, {formatConfidence(d.runner_up_confidence)}
            </p>
          )}
        </div>
        <div className="rounded-[6px] border border-panel-border p-3">
          <p className="text-sm text-ink-muted">Reason</p>
          <ul className="mt-1 space-y-0.5 font-semibold">
            {d.risk_flags.map((f) => (
              <li key={f}>{flagLabel(f)} flag</li>
            ))}
            {minConfidence !== null && <li>Confidence below {minConfidence.toFixed(2)}</li>}
          </ul>
        </div>
      </div>
    </article>
  );
}
