/** A failed API call, shown with what to do next. Backticks in the message become code. */
export function ErrorPanel({ message }: { message: string }) {
  const parts = message.split("`");
  return (
    <div role="alert" className="panel border-overdue px-5 py-4">
      <p className="font-semibold text-overdue">
        {parts.map((p, i) => (i % 2 ? <code key={i} className="rounded bg-paper px-1 font-mono text-ink">{p}</code> : p))}
      </p>
    </div>
  );
}
