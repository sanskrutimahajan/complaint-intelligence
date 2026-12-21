import type { Decision } from "@/lib/types";
import { historySentences } from "@/lib/desk";

/** The decision's audit history in plain sentences, oldest first. */
export function HistoryList({ decision, timeZone }: { decision: Decision; timeZone?: string }) {
  return (
    <section aria-labelledby="history-heading">
      <h3 id="history-heading" className="mb-2 text-sm font-semibold">
        History
      </h3>
      <ol className="space-y-1.5 text-sm">
        {historySentences(decision, timeZone).map((s, i) => (
          <li key={i}>{s}</li>
        ))}
      </ol>
    </section>
  );
}
