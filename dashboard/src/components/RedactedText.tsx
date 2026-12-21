// Complaint text as the service keeps it: personal details are already replaced by placeholders such as
// [CARD_NUMBER] (ADR 011). Each one is shown as a small labelled chip, so a reviewer can see what was
// removed and where, and a screen reader says "card number removed".

const LABELS: Record<string, string> = {
  CARD_NUMBER: "card number",
  SSN: "SSN",
  ACCOUNT_NUMBER: "account number",
  ROUTING_NUMBER: "routing number",
  PHONE: "phone",
  EMAIL: "email",
  NAME: "name",
  ADDRESS: "address",
  REDACTED: "redacted",
};

const PLACEHOLDER = new RegExp(`\\[(${Object.keys(LABELS).join("|")})\\]`, "g");

/** Split text into plain strings and placeholder types (exported for tests). */
export function splitRedactions(text: string): (string | { type: string })[] {
  const out: (string | { type: string })[] = [];
  let last = 0;
  for (const m of text.matchAll(PLACEHOLDER)) {
    if (m.index > last) out.push(text.slice(last, m.index));
    out.push({ type: m[1] });
    last = m.index + m[0].length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

export function RedactedText({ text }: { text: string }) {
  return (
    <>
      {splitRedactions(text).map((part, i) =>
        typeof part === "string" ? (
          part
        ) : (
          <span key={i} className="redaction" role="img" aria-label={`${LABELS[part.type]} removed`} data-redaction={part.type}>
            {LABELS[part.type]}
          </span>
        ),
      )}
    </>
  );
}

/** "2 card numbers, 1 SSN removed" from the API's counts; null if nothing was removed. */
export function redactionSummary(counts: Record<string, number> | undefined): string | null {
  const parts = Object.entries(counts ?? {})
    .filter(([, n]) => n > 0)
    .map(([type, n]) => `${n} ${LABELS[type] ?? type.toLowerCase()}${n === 1 ? "" : "s"}`);
  return parts.length ? `${parts.join(", ")} removed` : null;
}
