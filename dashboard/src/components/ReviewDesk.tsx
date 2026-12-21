"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { type Api, ApiError, api as defaultApi } from "@/lib/api";
import type { Decision, Stats } from "@/lib/types";
import { headingText, nextAfter, sortQueue, subheadingText } from "@/lib/desk";
import { CaseFile } from "./CaseFile";
import { DeadlineRail } from "./DeadlineRail";
import { HistoryList } from "./HistoryList";
import { QueueTable } from "./QueueTable";
import { ReviewForm } from "./ReviewForm";
import { ErrorPanel } from "./ErrorPanel";

const LEAVE_MS = 200;

const prefersReducedMotion = () =>
  typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

/** The review desk: deadline rail and queue on one side, the selected complaint on the other.
 * The selected complaint lives in the URL (`/?id=<complaint id>`), so a link opens straight to it. */
export function ReviewDesk({ client = defaultApi }: { client?: Api }) {
  const router = useRouter();
  const pathname = usePathname();
  const params = useSearchParams();
  const urlId = params.get("id");

  const [queue, setQueue] = useState<Decision[] | null>(null);
  const [stats, setStats] = useState<Stats | null>(null);
  const [products, setProducts] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [leaving, setLeaving] = useState<Set<number>>(new Set());
  const [saved, setSaved] = useState<string | null>(null);
  const [statsHidden, setStatsHidden] = useState(false);

  useEffect(() => {
    let live = true;
    // Analysts may not see desk statistics (ADR 010): a 403 there just means a smaller heading.
    const stats = client.stats().catch((e) => {
      if (e instanceof ApiError && e.status === 403) return null;
      throw e;
    });
    Promise.all([client.queue(), stats, client.products()])
      .then(([q, s, p]) => {
        if (!live) return;
        setQueue(sortQueue(q));
        setStats(s);
        setStatsHidden(s === null);
        setProducts(p);
      })
      .catch((e) => live && setError(e instanceof ApiError ? e.message : String(e)));
    return () => {
      live = false;
    };
  }, [client]);

  const selected = useMemo(() => {
    if (!queue?.length) return null;
    return urlId ? (queue.find((d) => d.complaint_id === urlId) ?? null) : queue[0];
  }, [queue, urlId]);

  const select = useCallback(
    (complaintId: string | null) => {
      router.replace(complaintId ? `${pathname}?id=${encodeURIComponent(complaintId)}` : pathname, { scroll: false });
    },
    [router, pathname],
  );
  const selectById = (id: number) => {
    const d = queue?.find((x) => x.id === id);
    if (d) select(d.complaint_id);
  };

  async function handleSave(finalProduct: string, note: string) {
    if (!selected || !queue) return;
    await client.review(selected.id, finalProduct, note);
    const next = nextAfter(queue, selected.id);
    const leavingId = selected.id;
    setSaved(`Review saved. Complaint #${selected.complaint_id} ${finalProduct === selected.product ? "confirmed as" : "corrected to"} ${finalProduct}.`);
    setLeaving((s) => new Set(s).add(leavingId));
    setStats((s) => s && { ...s, waiting: s.waiting - 1, reviewed: s.reviewed + 1, overdue: s.overdue - Number((selected.days_left ?? 0) < 0) });
    window.setTimeout(
      () => {
        setQueue((q) => q && q.filter((d) => d.id !== leavingId));
        setLeaving((s) => {
          const n = new Set(s);
          n.delete(leavingId);
          return n;
        });
        select(next ? next.complaint_id : null);
      },
      prefersReducedMotion() ? 0 : LEAVE_MS,
    );
  }

  if (error) return <ErrorPanel message={error} />;

  const loaded = queue !== null && (stats !== null || statsHidden);
  const waiting = stats?.waiting ?? queue?.length ?? 0;
  const overdue = stats?.overdue ?? queue?.filter((d) => (d.days_left ?? 0) < 0).length ?? 0;

  return (
    <div>
      <div className="mb-5 flex flex-wrap items-baseline gap-x-5 gap-y-1">
        <h1 className="text-2xl font-semibold">{loaded ? headingText(waiting) : "Loading the review queue."}</h1>
        {loaded && <p className="text-ink-muted">{subheadingText(overdue, stats ? stats.today_auto_route_share : undefined)}</p>}
      </div>

      <p role="status" aria-live="polite" className={saved ? "mb-4 rounded-[6px] border border-cleared bg-surface px-4 py-2 font-semibold text-cleared" : "sr-only"}>
        {saved ?? ""}
      </p>

      <div className="grid items-start gap-5 desk:grid-cols-[minmax(0,1fr)_minmax(0,1.05fr)]">
        <div className="space-y-5">
          {queue && queue.length > 0 && <DeadlineRail items={queue} selectedId={selected?.id ?? null} onSelect={selectById} />}
          <QueueTable items={queue} selectedId={selected?.id ?? null} leavingIds={leaving} onSelect={selectById} />
        </div>

        {queue && queue.length > 0 && (
          <div className="panel p-5 desk:sticky desk:top-4">
            {selected ? (
              <>
                <CaseFile decision={selected} />
                <hr className="my-5 border-rule-soft" />
                <ReviewForm
                  key={selected.id}
                  decision={selected}
                  products={products}
                  onSave={handleSave}
                  onSkip={() => {
                    const next = nextAfter(queue, selected.id);
                    if (next) select(next.complaint_id);
                  }}
                />
                <hr className="my-5 border-rule-soft" />
                <HistoryList decision={selected} />
              </>
            ) : (
              <p className="text-ink-muted">
                Complaint #{urlId} isn&apos;t waiting for review. It may already be reviewed; the audit log has its record.
              </p>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
