import type { Correction } from "@/lib/types";
import { HIGH_CORRECTION_RATE } from "@/lib/desk";

/** How often reviewers changed the model's product, per product. Highest rate first (the API sorts). */
export function CorrectionsTable({ rows }: { rows: Correction[] }) {
  return (
    <section className="panel" aria-labelledby="corrections-heading">
      <div className="border-b border-rule px-5 py-3">
        <h2 id="corrections-heading" className="text-base font-semibold">
          Corrections by product
        </h2>
        <p className="mt-1 text-sm text-ink-muted">
          Reviewed complaints only. A high rate points to a product the model confuses.
        </p>
      </div>
      {rows.length === 0 ? (
        <p className="px-5 py-4 text-ink-muted">No reviews yet. Corrections appear here once reviewers confirm or change products.</p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-sm">
            <thead>
              <tr className="border-b border-rule text-left text-ink-muted">
                <th scope="col" className="px-5 py-2 font-semibold">Product</th>
                <th scope="col" className="px-3 py-2 text-right font-semibold">Reviewed</th>
                <th scope="col" className="px-5 py-2 text-right font-semibold">Corrected</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const high = r.correction_rate > HIGH_CORRECTION_RATE;
                return (
                  <tr key={r.product} className={"border-b border-rule-soft " + (high ? "font-semibold" : "")} data-testid="correction-row">
                    <td className="px-5 py-2.5">{r.product}</td>
                    <td className="px-3 py-2.5 text-right">{r.reviewed}</td>
                    <td className="px-5 py-2.5 text-right">
                      {r.corrected} ({Math.round(r.correction_rate * 100)}%)
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
