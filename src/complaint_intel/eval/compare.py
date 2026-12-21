"""Phase 2 comparison: one results table across every router, then pick the production model.

    python -m complaint_intel.eval.compare

Every row is scored on the same 2,000-complaint test sample (``prompting.SAMPLE_PATH``), so the
numbers are like-for-like. Rows whose run has not finished yet are shown as "pending", not dropped.

A model scored on only part of the sample (e.g. Gemini zero-shot, stopped at 200 complaints by the free-tier
quota) is never mixed into the main table: its macro-F1 on fewer, easier-or-harder complaints is not comparable.
It gets its own "N-complaint subset" table instead, where every other finished model is re-scored on exactly
those N complaints, each with its own (wider) 95% interval, plus a paired difference against the subset model.
Subset models are not eligible for selection.

Selection rule (ADR 007):
  1. Eligible = finished, p95 latency within budget, cost per 1K complaints within budget,
     unparseable answers within budget. Cost uses paid-tier prices, because the free tier is not
     something a bank could run in production.
  2. Among eligible rows, take the highest macro-F1.
  3. If its lead over the simplest eligible model (TF-IDF) is not significant (paired bootstrap 95%
     interval on the macro-F1 difference includes 0), keep the simpler model.

Outputs: ``artifacts/comparison.json``, ``artifacts/comparison.md`` and one confusion-matrix PNG
per finished model in ``artifacts/confusion/``.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from complaint_intel.config import PATHS, SELECTION

# key, display name, metrics file, where the sample metrics live inside it
MODELS: list[tuple[str, str, str, str | None]] = [
    ("tfidf", "TF-IDF + logistic regression", "metrics_tfidf_sample.json", None),
    ("prompt_ollama_zero", "Qwen2.5 7B, zero-shot (Ollama)", "metrics_prompt_ollama_zero.json", None),
    ("prompt_ollama_few", "Qwen2.5 7B, few-shot (Ollama)", "metrics_prompt_ollama_few.json", None),
    ("prompt_gemini_zero", "Gemini 3.5 Flash-Lite, zero-shot", "metrics_prompt_gemini_zero.json", None),
    ("prompt_gemini_few", "Gemini 3.5 Flash-Lite, few-shot", "metrics_prompt_gemini_few.json", None),
    ("encoder", "Fine-tuned DistilBERT (CPU)", "metrics_encoder.json", "sample"),
    ("encoder_gpu", "Fine-tuned DistilBERT (GPU)", "metrics_encoder.json", "sample_gpu"),
    ("lora", "Qwen2.5 1.5B + LoRA (CPU)", "metrics_lora.json", "sample"),
    ("lora_gpu", "Qwen2.5 1.5B + LoRA (GPU)", "metrics_lora.json", "sample_gpu"),
]
BASELINE = "tfidf"


@dataclass
class Row:
    key: str
    name: str
    status: str  # "done" | "pending" | "subset" (scored on part of the sample: own table, not selectable)
    measured_on: str = ""  # hardware the latency was timed on
    macro_f1: float | None = None
    accuracy: float | None = None
    f1_ci: tuple[float, float] | None = None
    p95_ms: float | None = None
    cost_per_1k_usd: float | None = None  # what we actually paid
    paid_cost_per_1k_usd: float | None = None  # at paid-tier prices; the number the budget uses
    unparseable_rate: float | None = None
    n: int | None = None
    eligible: bool = False
    why_not: str = ""


def load_rows(artifacts: Path) -> tuple[list[Row], dict[str, dict]]:
    rows, metrics = [], {}
    for key, name, fname, section in MODELS:
        path = artifacts / fname
        if not path.exists():
            rows.append(Row(key, name, "pending", why_not="not run yet"))
            continue
        m = json.loads(path.read_text())
        if section and section not in m:  # e.g. scored on the Mac only, so no GPU view
            rows.append(Row(key, name, "pending", why_not=f"no '{section}' view"))
            continue
        m = m[section] if section else m
        metrics[key] = m
        cost = m.get("cost_per_1k_usd", 0.0)
        rows.append(Row(
            key, name, "done",
            macro_f1=m["routing"]["macro_f1"], accuracy=m["routing"]["accuracy"],
            p95_ms=m.get("latency", {}).get("p95_ms"), measured_on=m.get("latency", {}).get("measured_on", ""),
            cost_per_1k_usd=cost, paid_cost_per_1k_usd=m.get("estimated_paid_cost_per_1k_usd", cost),
            unparseable_rate=m.get("unparseable_rate", 0.0), n=m.get("n"),
        ))
    return rows, metrics


def load_predictions(artifacts: Path, key: str):
    import pandas as pd

    path = artifacts / "predictions" / f"{key.removesuffix('_gpu')}.parquet"  # CPU and GPU rows share predictions
    return pd.read_parquet(path) if path.exists() else None


def bootstrap_f1(y_true, y_pred, labels, n: int, seed: int) -> tuple[float, float]:
    """95% interval for macro-F1, resampling complaints."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    stats = [f1_score(y_true[i], y_pred[i], labels=labels, average="macro", zero_division=0)
             for i in (rng.integers(0, len(y_true), len(y_true)) for _ in range(n))]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def paired_diff(a, b, labels, n: int, seed: int) -> dict:
    """Macro-F1(a) - macro-F1(b) on the same complaints, with a paired bootstrap 95% interval.

    ``a`` and ``b`` are prediction frames; only complaints both models answered are compared.
    """
    j = a.merge(b, on="complaint_id", suffixes=("_a", "_b"))
    y, pa, pb = j["y_true_a"].to_numpy(), j["y_pred_a"].to_numpy(), j["y_pred_b"].to_numpy()

    def f1(t, p):
        return f1_score(t, p, labels=labels, average="macro", zero_division=0)

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        diffs.append(f1(y[i], pa[i]) - f1(y[i], pb[i]))
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    return {"diff": float(f1(y, pa) - f1(y, pb)), "ci": [lo, hi], "n": int(len(y)), "significant": lo > 0 or hi < 0}


def apply_budget(rows: list[Row]) -> None:
    for r in rows:
        if r.status != "done":
            continue
        reasons = []
        if r.p95_ms is None or r.p95_ms > SELECTION.max_p95_ms:
            reasons.append(f"p95 {r.p95_ms:.0f} ms > {SELECTION.max_p95_ms:.0f} ms" if r.p95_ms is not None else "no latency")
        if (r.paid_cost_per_1k_usd or 0) > SELECTION.max_cost_per_1k_usd:
            reasons.append(f"${r.paid_cost_per_1k_usd:.2f}/1K > ${SELECTION.max_cost_per_1k_usd:.2f}")
        if (r.unparseable_rate or 0) > SELECTION.max_unparseable_rate:
            reasons.append(f"unparseable {r.unparseable_rate:.1%}")
        r.eligible, r.why_not = not reasons, "; ".join(reasons)


def choose(rows: list[Row], preds: dict, labels: list[str]) -> dict:
    eligible = [r for r in rows if r.eligible]
    if not eligible:
        return {"model": None, "reason": "no finished model is within budget"}
    best = max(eligible, key=lambda r: r.macro_f1)
    base = next((r for r in eligible if r.key == BASELINE), None)
    if base is None or best.key == BASELINE:
        return {"model": best.key, "reason": "highest macro-F1 within budget"}
    if best.key not in preds or BASELINE not in preds:
        return {"model": best.key, "reason": "highest macro-F1 within budget (no per-complaint predictions to test significance)"}
    d = paired_diff(preds[best.key], preds[BASELINE], labels, SELECTION.bootstrap_samples, SELECTION.bootstrap_seed)
    if d["significant"] and d["diff"] > 0:
        return {"model": best.key, "reason": f"highest macro-F1 within budget; beats TF-IDF by {d['diff']:+.3f} "
                f"(95% CI {d['ci'][0]:+.3f} to {d['ci'][1]:+.3f})", "vs_baseline": d}
    return {"model": BASELINE, "reason": f"{best.name} leads by {d['diff']:+.3f} but the 95% CI "
            f"({d['ci'][0]:+.3f} to {d['ci'][1]:+.3f}) includes 0; keep the simpler model", "vs_baseline": d}


def subset_comparison(sub: Row, rows: list[Row], preds: dict, labels: list[str]) -> dict:
    """Re-score every finished model on exactly the complaints the subset model answered.

    Each model gets its own bootstrap interval on those complaints (wider than on the full sample, which is
    the honest cost of fewer complaints), and a paired difference against the subset model.
    """
    ids = set(preds[sub.key]["complaint_id"])
    n, seed = SELECTION.bootstrap_samples, SELECTION.bootstrap_seed
    out = []
    for r in [sub] + [r for r in rows if r.status == "done" and r.key in preds]:
        p = preds[r.key][preds[r.key]["complaint_id"].isin(ids)]
        if len(p) < len(ids):
            continue  # does not cover every subset complaint: not a like-for-like row
        f1 = float(f1_score(p["y_true"], p["y_pred"], labels=labels, average="macro", zero_division=0))
        entry = {"key": r.key, "name": r.name, "macro_f1": f1, "accuracy": float((p["y_true"] == p["y_pred"]).mean()),
                 "f1_ci": list(bootstrap_f1(p["y_true"], p["y_pred"], labels, n, seed)), "vs_subset_model": None}
        if r.key != sub.key:
            entry["vs_subset_model"] = paired_diff(p, preds[sub.key], labels, n, seed)
        out.append(entry)
    return {"model": sub.key, "name": sub.name, "n": len(ids), "rows": out}


def subset_markdown(sub: dict) -> str:
    name = sub["name"]
    out = [f"**{sub['n']:,}-complaint subset: {name}.** Scored on only {sub['n']:,} complaints, so it is kept out of "
           f"the main table and is not eligible for selection. Every model below is scored on the same {sub['n']:,} "
           "complaints; the 95% intervals are wider than on the full sample.", "",
           f"| Model (on these {sub['n']:,} complaints) | Macro-F1 (95% CI) | Accuracy | Difference vs {name} (95% CI) |",
           "|---|---|---|---|"]
    for e in sub["rows"]:
        d = e["vs_subset_model"]
        diff = "reference" if d is None else (f"{d['diff']:+.3f} ({d['ci'][0]:+.3f} to {d['ci'][1]:+.3f})"
                                             f"{'' if d['significant'] else ', not significant'}")
        label = f"{e['name']} ({sub['n']:,}-complaint subset)" if e["key"] == sub["model"] else e["name"]
        out.append(f"| {label} | {e['macro_f1']:.3f} ({e['f1_ci'][0]:.3f}–{e['f1_ci'][1]:.3f}) | "
                   f"{e['accuracy']:.1%} | {diff} |")
    return "\n".join(out)


def _fmt(v, f):
    return "pending" if v is None else format(v, f)


def to_markdown(rows: list[Row], decision: dict) -> str:
    out = ["| Model | Macro-F1 (95% CI) | Accuracy | p95 latency | Measured on | Cost / 1K (paid tier) | Unparseable | Within budget |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.status == "subset":
            continue  # reported in its own subset table, never mixed into this one
        if r.status != "done":
            out.append(f"| {r.name} | pending | | | | | | |")
            continue
        ci = f" ({r.f1_ci[0]:.3f}–{r.f1_ci[1]:.3f})" if r.f1_ci else ""
        out.append(f"| {r.name} | {r.macro_f1:.3f}{ci} | {r.accuracy:.1%} | {_fmt(r.p95_ms, '.1f')} ms | {r.measured_on} | "
                   f"${r.paid_cost_per_1k_usd:.2f} | {r.unparseable_rate:.1%} | {'yes' if r.eligible else 'no: ' + r.why_not} |")
    pick = next((r.name for r in rows if r.key == decision.get("model")), "none yet")
    out += ["", f"Production router: **{pick}**. {decision['reason'][:1].upper() + decision['reason'][1:]}.",
            "", "Latency is per complaint, one at a time, on the hardware shown. Models over the latency budget are "
            "excluded for speed on that hardware, not for quality: their macro-F1 is still reported."]
    return "\n".join(out)


def plot_confusion(m: dict, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(m["routing"]["confusion_matrix"], dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)  # row = true product, so the diagonal is recall
    labels = [lbl if len(lbl) <= 28 else lbl[:26] + "…" for lbl in m["routing"]["labels"]]
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted product")
    ax.set_ylabel("True product")
    ax.set_title(f"{title}  (macro-F1 {m['routing']['macro_f1']:.3f})")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run(artifacts: Path = PATHS.artifacts_dir, plots: bool = True) -> dict:
    rows, metrics = load_rows(artifacts)
    labels = next((m["routing"]["labels"] for m in metrics.values()), [])
    full_n = max((r.n or 0 for r in rows if r.status == "done"), default=0)
    for r in rows:
        if r.status == "done" and r.n is not None and r.n < full_n:
            r.status, r.why_not = "subset", f"scored on {r.n:,} of {full_n:,} complaints"
    preds = {}
    for r in rows:
        if r.status not in ("done", "subset"):
            continue
        p = load_predictions(artifacts, r.key)
        if p is not None:
            preds[r.key] = p
            r.f1_ci = bootstrap_f1(p["y_true"], p["y_pred"], labels, SELECTION.bootstrap_samples, SELECTION.bootstrap_seed)
        if plots and not r.key.endswith("_gpu"):  # same predictions as the CPU row
            plot_confusion(metrics[r.key], r.name, artifacts / "confusion" / f"{r.key}.png")
    apply_budget(rows)
    decision = choose(rows, preds, labels)
    subsets = [subset_comparison(r, rows, preds, labels) for r in rows if r.status == "subset" and r.key in preds]
    report = {"budget": {"max_p95_ms": SELECTION.max_p95_ms, "max_cost_per_1k_usd": SELECTION.max_cost_per_1k_usd,
                         "max_unparseable_rate": SELECTION.max_unparseable_rate},
              "rows": [r.__dict__ for r in rows], "decision": decision, "subsets": subsets}
    (artifacts / "comparison.json").write_text(json.dumps(report, indent=2))
    md = to_markdown(rows, decision)
    for sub in subsets:
        md += "\n\n" + subset_markdown(sub)
    (artifacts / "comparison.md").write_text(md + "\n")
    return {"report": report, "markdown": md}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    print(run(plots=not args.no_plots)["markdown"])


if __name__ == "__main__":
    main()
