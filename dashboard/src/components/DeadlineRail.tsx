"use client";

import type { Decision } from "@/lib/types";
import { DUE_SOON_DAYS, RESPONSE_DAYS, partitionRail, railLabel, railPosition } from "@/lib/desk";

interface Props {
  items: Decision[]; // waiting complaints
  selectedId: number | null;
  onSelect: (id: number) => void;
}

const STACK_STEP = 13; // px between marks on the same day
const MAX_STACK = 5; // beyond this, marks share the top row

/**
 * Where every waiting complaint sits between "Received" and "Response due". Risk-flagged complaints are solid
 * ink circles, low-confidence-only ones are ink rings, overdue ones leave the track for the red bin on the right.
 *
 * The rail is a picture (role="img") with its counts in words; the marks are a mouse shortcut. Keyboard and
 * screen-reader users select complaints from the queue table, which lists the same complaints.
 */
export function DeadlineRail({ items, selectedId, onSelect }: Props) {
  const { marks, overdue } = partitionRail(items);
  const rows = Math.min(MAX_STACK, Math.max(1, ...marks.map((m) => m.stack + 1)));
  const trackHeight = 20 + rows * STACK_STEP;
  const soonLeft = railPosition(DUE_SOON_DAYS) * 100;

  return (
    <section className="panel px-5 pb-3 pt-4" aria-labelledby="rail-heading">
      <h2 id="rail-heading" className="mb-3 text-sm font-semibold">
        Time to respond
      </h2>
      <div role="img" aria-label={railLabel(marks, overdue.length)} className="flex items-stretch gap-5">
        <div className="relative flex-1" data-testid="rail-track">
          <div className="relative" style={{ height: trackHeight }}>
            {/* last 3 days before the response is due */}
            <div
              className="absolute inset-y-0 rounded-sm bg-due-soon-band/70"
              style={{ left: `${soonLeft}%`, right: 0 }}
              data-testid="due-soon-band"
            />
            <div className="absolute inset-x-0 h-0.5 bg-rule" style={{ top: trackHeight - 10 }} />
            {[0, 1 / 3, 2 / 3, 1].map((x) => (
              <div key={x} className="absolute w-px bg-rule" style={{ left: `${x * 100}%`, top: trackHeight - 16, height: 12 }} />
            ))}
            {marks.map((m) => {
              const selected = m.id === selectedId;
              const size = selected ? 16 : 11;
              const top = trackHeight - 10 - size / 2 - Math.min(m.stack, MAX_STACK - 1) * STACK_STEP;
              return (
                <button
                  key={m.id}
                  type="button"
                  tabIndex={-1}
                  aria-hidden="true"
                  data-testid="rail-mark"
                  data-kind={m.kind}
                  data-selected={selected || undefined}
                  title={`Complaint #${m.complaintId}, ${m.daysLeft} days left`}
                  onClick={() => onSelect(m.id)}
                  className={
                    "absolute -translate-x-1/2 rounded-full " +
                    (m.kind === "risk" ? "bg-ink" : "border-2 border-ink bg-surface") +
                    (selected ? " outline-2 outline-offset-2 outline-ink" : "")
                  }
                  style={{ left: `${m.left * 100}%`, top, width: size, height: size, zIndex: selected ? 2 : 1 }}
                />
              );
            })}
          </div>
          <div className="relative mt-1 h-5 text-xs text-ink-muted">
            <span className="absolute left-0">Received</span>
            <span className="absolute -translate-x-1/2" style={{ left: `${(1 / 3) * 100}%` }}>
              10 days left
            </span>
            <span className="absolute -translate-x-1/2" style={{ left: `${(2 / 3) * 100}%` }}>
              5 days left
            </span>
            <span className="absolute right-0">Response due</span>
          </div>
        </div>

        <div className="flex w-36 shrink-0 flex-col justify-end border-l border-rule-soft pl-4" data-testid="overdue-bin">
          <div className="mb-1 flex max-h-16 flex-wrap content-end gap-1 overflow-hidden">
            {overdue.map((id) => (
              <button
                key={id}
                type="button"
                tabIndex={-1}
                aria-hidden="true"
                data-testid="overdue-mark"
                onClick={() => onSelect(id)}
                className={"h-2.5 w-2.5 bg-overdue" + (id === selectedId ? " outline-2 outline-offset-1 outline-ink" : "")}
              />
            ))}
          </div>
          <p className="text-sm font-semibold text-overdue">{overdue.length} overdue</p>
        </div>
      </div>

      <ul className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-xs text-ink-muted" aria-label="Legend">
        <li className="flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-2.5 rounded-full bg-ink" aria-hidden="true" /> Risk flag
        </li>
        <li className="flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-2.5 rounded-full border-2 border-ink" aria-hidden="true" /> Low confidence
        </li>
        <li className="flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-2.5 bg-overdue" aria-hidden="true" /> Overdue
        </li>
        <li className="flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-4 rounded-sm bg-due-soon-band" aria-hidden="true" /> Last {DUE_SOON_DAYS} of {RESPONSE_DAYS} days
        </li>
      </ul>
    </section>
  );
}
