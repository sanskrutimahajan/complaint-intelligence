"use client";

import { useId, useState } from "react";
import type { Decision } from "@/lib/types";

interface Props {
  decision: Decision;
  products: string[];
  onSave: (finalProduct: string, note: string) => Promise<void>;
  onSkip: () => void;
}

/** Confirm the model's product or save a correction. The review is recorded against whoever is signed in
 * (the API takes it from the session, so there is no name to type or fake). Render with `key={decision.id}` so each complaint starts from its own prediction with an empty note. */
export function ReviewForm({ decision, products, onSave, onSkip }: Props) {
  const id = useId();
  const [product, setProduct] = useState(decision.product);
  const [note, setNote] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);


  const changed = product !== decision.product;

  async function save(finalProduct: string) {
    setError(null);
    setSaving(true);
    try {
      await onSave(finalProduct, note);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  }

  return (
    <form
      aria-labelledby={`${id}-heading`}
      onSubmit={(e) => {
        e.preventDefault();
        void save(decision.product);
      }}
    >
      <h3 id={`${id}-heading`} className="mb-3 text-sm font-semibold">
        Your review
      </h3>
      <div>
        <div>
          <label htmlFor={`${id}-product`} className="label">
            Product
          </label>
          <select id={`${id}-product`} className="field" value={product} onChange={(e) => setProduct(e.target.value)}>
            {products.map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>
        </div>
      </div>
      <div className="mt-3">
        <label htmlFor={`${id}-note`} className="label">
          Note <span className="font-normal text-ink-muted">(optional)</span>
        </label>
        <textarea id={`${id}-note`} className="field min-h-20" rows={2} value={note} onChange={(e) => setNote(e.target.value)} />
      </div>

      {error && (
        <p role="alert" className="mt-3 text-sm font-semibold text-overdue">
          {error}
        </p>
      )}

      <div className="mt-4 flex flex-wrap items-center gap-3">
        <button type="submit" className="btn btn-primary" disabled={saving}>
          Confirm {decision.product}
        </button>
        <button type="button" className="btn btn-secondary" disabled={!changed || saving} onClick={() => void save(product)}>
          Save correction
        </button>
        <button type="button" className="min-h-11 px-2 font-semibold underline" onClick={onSkip}>
          Skip to next
        </button>
      </div>
    </form>
  );
}
