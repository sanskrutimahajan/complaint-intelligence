// Pure logic and wording for the desk. No React here, so it is easy to test.
import type { Decision, Outcome } from "./types";

export const RESPONSE_DAYS = 15;
export const DUE_SOON_DAYS = 3;
/** CFPB "Submitted via" values, as the API accepts them (GET /channels). */
export const CHANNELS = ["Web", "Phone", "Email", "Postal mail", "Referral", "Fax"] as const;

// ---------------------------------------------------------------- wording helpers

export const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

const FLAG_LABELS: Record<string, string> = { older_american: "Older American", servicemember: "Servicemember" };
export const flagLabel = (flag: string) =>
  FLAG_LABELS[flag] ?? flag.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());

/** Why a flag fired, in a plain sentence. The flags come from a text model, so the wording says what the
 * complaint suggests rather than what the customer reported. */
const FLAG_SENTENCES: Record<string, string> = {
  older_american: "The complaint suggests the customer is 62 or older.",
  servicemember: "The complaint suggests the customer is a servicemember, veteran or military family member.",
};
export const flagSentence = (flag: string) => FLAG_SENTENCES[flag] ?? `${flagLabel(flag)} flag raised.`;

export type Tone = "overdue" | "soon" | "normal";

/** Response text rules: overdue in red, due within 3 days in due-soon text, otherwise plain ink. */
export function responseText(daysLeft: number | null): { text: string; tone: Tone } {
  if (daysLeft === null) return { text: "No due date", tone: "normal" };
  if (daysLeft < 0) return { text: `Overdue ${plural(-daysLeft, "day")}`, tone: "overdue" };
  if (daysLeft === 0) return { text: "Due today", tone: "soon" };
  return { text: `Due in ${plural(daysLeft, "day")}`, tone: daysLeft <= DUE_SOON_DAYS ? "soon" : "normal" };
}

export const toneClass: Record<Tone, string> = {
  overdue: "text-overdue font-semibold",
  soon: "text-due-soon-text font-semibold",
  normal: "text-ink",
};

/** The confidence threshold this decision fell below, read from its own recorded reason
 * ("low confidence (0.42 < 0.60)"), or null. Each decision keeps the threshold in force when it was made:
 * v0.1 used 0.60 on raw scores, v0.2 a tuned threshold on calibrated ones, so the desk never recomputes it. */
export function lowConfidenceThreshold(d: Pick<Decision, "reasons">): number | null {
  for (const r of d.reasons ?? []) {
    const m = /^low confidence \([\d.]+ < ([\d.]+)\)$/.exec(r);
    if (m) return Number(m[1]);
  }
  return null;
}

/** Confidence to two decimals, rounded DOWN: 0.9497 shows as 0.94, never as 0.95, so a shown score
 * never appears to clear a threshold it missed. */
export const formatConfidence = (x: number | null | undefined) => (Math.floor((x ?? 0) * 100 + 1e-9) / 100).toFixed(2);

export const isLowConfidence = (d: Pick<Decision, "reasons">) => lowConfidenceThreshold(d) !== null;

/** "Risk flag: Older American", "Confidence below 0.95", or both. */
export function whyHere(d: Pick<Decision, "risk_flags" | "reasons">): string {
  const parts: string[] = [];
  const min = lowConfidenceThreshold(d);
  if (d.risk_flags.length) parts.push(`Risk flag${d.risk_flags.length > 1 ? "s" : ""}: ${d.risk_flags.map(flagLabel).join(", ")}`);
  if (min !== null) parts.push(`${parts.length ? "confidence" : "Confidence"} below ${min.toFixed(2)}`);
  return parts.join("; ") || "Sent to review";
}

// ---------------------------------------------------------------- queue

/** Risk-flagged first, then earliest due date (overdue before due), then oldest decision. Same order as the API. */
export function sortQueue<T extends Pick<Decision, "id" | "risk_flags" | "due_date">>(items: T[]): T[] {
  return [...items].sort((a, b) => {
    const risk = Number(b.risk_flags.length > 0) - Number(a.risk_flags.length > 0);
    if (risk) return risk;
    const due = (a.due_date ?? "9999").localeCompare(b.due_date ?? "9999");
    return due || a.id - b.id;
  });
}

export type QueueFilter = "all" | "risk" | "overdue";

export function filterQueue<T extends Pick<Decision, "risk_flags" | "days_left">>(items: T[], f: QueueFilter): T[] {
  if (f === "risk") return items.filter((d) => d.risk_flags.length > 0);
  if (f === "overdue") return items.filter((d) => d.days_left !== null && d.days_left < 0);
  return items;
}

/** The complaint to select after `id` leaves the queue: the next one down, else the one above, else none. */
export function nextAfter<T extends Pick<Decision, "id">>(items: T[], id: number): T | null {
  const i = items.findIndex((d) => d.id === id);
  if (i === -1) return items[0] ?? null;
  return items[i + 1] ?? items[i - 1] ?? null;
}

// ---------------------------------------------------------------- deadline rail

/** Position on the rail, 0 = just received, 1 = response due. Clamped to the track. */
export function railPosition(daysLeft: number, total = RESPONSE_DAYS): number {
  return Math.min(1, Math.max(0, (total - daysLeft) / total));
}

export type MarkKind = "risk" | "low_confidence";

export interface RailMark {
  id: number;
  complaintId: string;
  left: number; // 0..1
  stack: number; // 0 for the first mark at this position, 1 for the next, ...
  kind: MarkKind;
  daysLeft: number;
}

/** Split waiting complaints into marks on the track and the overdue bin. Overdue complaints are never placed on
 * the track. Marks on the same day are stacked so none hides another. */
export function partitionRail(items: Pick<Decision, "id" | "complaint_id" | "days_left" | "risk_flags">[]) {
  const marks: RailMark[] = [];
  const overdue: number[] = [];
  const perDay = new Map<number, number>();
  for (const d of items) {
    if (d.days_left === null) continue;
    if (d.days_left < 0) {
      overdue.push(d.id);
      continue;
    }
    const day = Math.min(d.days_left, RESPONSE_DAYS);
    const stack = perDay.get(day) ?? 0;
    perDay.set(day, stack + 1);
    marks.push({
      id: d.id,
      complaintId: d.complaint_id,
      left: railPosition(day),
      stack,
      kind: d.risk_flags.length > 0 ? "risk" : "low_confidence",
      daysLeft: d.days_left,
    });
  }
  return { marks, overdue };
}

/** What the rail shows, in words, for screen readers. */
export function railLabel(marks: RailMark[], overdue: number): string {
  const soon = marks.filter((m) => m.daysLeft <= DUE_SOON_DAYS).length;
  const risk = marks.filter((m) => m.kind === "risk").length;
  return (
    `Response deadlines for ${plural(marks.length + overdue, "waiting complaint")}. ` +
    `${overdue} overdue, ${soon} due within ${DUE_SOON_DAYS} days, ${marks.length - soon} with more time. ` +
    `${risk} of those on the track have a risk flag, ${marks.length - risk} are low confidence only.`
  );
}

// ---------------------------------------------------------------- dates and history

/** "Dec 8, 9:14 AM" in the analyst's time zone. */
/** "Text deleted under retention policy." with the date, for decisions whose text is gone. */
export function retentionNote(d: { text_deleted_at?: string | null }): string | null {
  return d.text_deleted_at ? `Text deleted under retention policy on ${formatDay(d.text_deleted_at.slice(0, 10))}.` : null;
}

export function formatWhen(iso: string, timeZone?: string): string {
  const d = new Date(iso);
  const date = d.toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone });
  const time = d.toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit", timeZone });
  return `${date}, ${time}`;
}

/** "Dec 8" (plain calendar date, no time-zone shift). */
export function formatDay(isoDate: string | null): string {
  if (!isoDate) return "";
  const [y, m, d] = isoDate.slice(0, 10).split("-").map(Number);
  const dt = new Date(Date.UTC(y, m - 1, d));
  const thisYear = new Date().getUTCFullYear() === y;
  return dt.toLocaleDateString("en-US", { month: "short", day: "numeric", ...(thisYear ? {} : { year: "numeric" }), timeZone: "UTC" });
}

const MODEL_NAMES: Record<string, string> = { tfidf_logreg: "TF-IDF model" };
export const modelName = (name: string) => MODEL_NAMES[name] ?? name;

/** The decision's history as plain sentences, oldest first. */
export function historySentences(d: Decision, timeZone?: string): string[] {
  const version = d.model_version ? ` (v${d.model_version})` : "";
  const routed =
    d.action === "auto_route"
      ? `routed to ${d.product} without review`
      : "sent to review";
  const out = [`${formatWhen(d.created_at, timeZone)}. Routed by the ${modelName(d.model)}${version} and ${routed}.`];
  const scores = Object.entries(d.risk_scores ?? {});
  if (scores.length) {
    out.push(
      scores
        .map(([f, s]) =>
          `${flagLabel(f)} score ${s.score.toFixed(2)}, ${s.score >= s.threshold ? "above" : "below"} the ${s.threshold.toFixed(2)} threshold`,
        )
        .join(". ") + ".",
    );
  }
  for (const r of d.reviews ?? []) {
    const what = r.final_product === d.product ? `Confirmed by ${r.reviewer}` : `Corrected to ${r.final_product} by ${r.reviewer}`;
    out.push(`${formatWhen(r.reviewed_at, timeZone)}. ${what}.${r.note ? ` Note: ${r.note}` : ""}`);
  }
  return out;
}

// ---------------------------------------------------------------- audit

export const actionLabel = (a: Decision["action"]) => (a === "auto_route" ? "Routed without review" : "Sent to review");

export interface OutcomeView {
  word: string; // the coloured word
  rest: string; // the plain rest of the sentence
  tone: "cleared" | "soon" | "overdue" | "plain";
}

export function outcomeView(d: Pick<Decision, "outcome" | "reviewer" | "final_product" | "days_left">): OutcomeView {
  const o: Outcome = d.outcome;
  if (o === "confirmed") return { word: "Confirmed", rest: ` by ${d.reviewer}`, tone: "cleared" };
  if (o === "corrected") return { word: "Corrected", rest: ` to ${d.final_product} by ${d.reviewer}`, tone: "soon" };
  if (o === "waiting" && d.days_left !== null && d.days_left < 0) return { word: "Overdue, still waiting", rest: "", tone: "overdue" };
  if (o === "waiting") return { word: "Waiting", rest: "", tone: "plain" };
  return { word: "No review needed", rest: "", tone: "plain" };
}

export const HIGH_CORRECTION_RATE = 0.15;

// ---------------------------------------------------------------- page heading

export function headingText(waiting: number): string {
  return waiting === 1 ? "1 complaint is waiting for a reviewer." : `${waiting} complaints are waiting for a reviewer.`;
}

/** `todayShare` undefined: the user can't see desk statistics (analysts), so only the overdue count shows. */
export function subheadingText(overdue: number, todayShare?: number | null): string {
  const past = overdue === 1 ? "1 is past its response date." : `${overdue} are past their response date.`;
  if (todayShare === undefined) return past;
  const today =
    todayShare === null
      ? "No complaints have been routed today yet."
      : `${Math.round(todayShare * 100)}% of today's complaints were routed without review.`;
  return `${past} ${today}`;
}
