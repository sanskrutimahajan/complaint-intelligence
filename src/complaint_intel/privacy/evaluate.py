"""Measure redaction on the synthetic complaints: ``make redaction-report`` (ADR 011).

    python -m complaint_intel.privacy.evaluate                      # both spaCy models
    python -m complaint_intel.privacy.evaluate --models en_core_web_sm

For each planted detail: **caught** if every letter and digit of it ends up inside a redacted span (of any
type: what matters is that it's gone), and **right type** if the placeholder names its type.
**Precision**: the share of redacted spans that cover planted details; the rest are false alarms, listed
in the report so they can be read.

Two synthetic sets: seed 7, which the recognizers were tuned on, and seed 2027, a held-out set nobody
looked at while tuning. Both come from the same sentence templates, so the held-out set tests new values,
not new wording; real complaints will be messier than either.

Addresses are scored twice: by our street-address pattern, which the redactor uses, and by spaCy's own
place entities (FAC, GPE, LOC), which it doesn't, to show what a language model alone would catch.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from complaint_intel.privacy.redact import TYPES, Found, Redactor, get_redactor
from complaint_intel.privacy.synthetic import Example, make_examples

GATED = ("CARD_NUMBER", "SSN")  # CI fails below 100% recall on these
SETS = {"tuning": 7, "held_out": 2027}


def _covered(text: str, start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return all(any(s <= i < e for s, e in spans) for i in range(start, end) if text[i].isalnum())


def _type_at(finds: list[Found], start: int, end: int) -> str | None:
    """The type of the find that covers most of [start, end)."""
    best, most = None, 0
    for f in finds:
        overlap = min(end, f.end) - max(start, f.start)
        if overlap > most:
            best, most = f.type, overlap
    return best


def score(examples: list[Example], redactor: Redactor) -> dict:
    per = {t: {"planted": 0, "caught": 0, "right_type": 0, "missed": []} for t in TYPES}
    spans_total, spans_true, false_alarms = 0, 0, []
    for e in examples:
        finds = redactor.find(e.text)
        spans = [(f.start, f.end) for f in finds]
        for p in e.planted:
            row = per[p.type]
            row["planted"] += 1
            if _covered(e.text, p.start, p.end, spans):
                row["caught"] += 1
                row["right_type"] += _type_at(finds, p.start, p.end) == p.type
            else:
                row["missed"].append({"id": e.id, "value": p.value})
        truth = [(p.start, p.end) for p in e.planted] + e.allowed
        for f in finds:
            spans_total += 1
            if any(f.start < te and ts < f.end for ts, te in truth):
                spans_true += 1
            else:
                false_alarms.append({"id": e.id, "type": f.type, "text": e.text[f.start:f.end]})
    for row in per.values():
        n = row["planted"]
        row["recall"] = round(row["caught"] / n, 4) if n else None
        row["right_type_share"] = round(row["right_type"] / row["caught"], 4) if row["caught"] else None
    planted = sum(r["planted"] for r in per.values())
    caught = sum(r["caught"] for r in per.values())
    return {
        "examples": len(examples),
        "per_type": per,
        "overall_recall": round(caught / planted, 4),
        "precision": round(spans_true / spans_total, 4) if spans_total else None,
        "spans": spans_total,
        "false_alarms": false_alarms,
    }


def address_by_language_model(examples: list[Example], redactor: Redactor) -> dict:
    """Street addresses caught by spaCy's place entities alone (not used for redaction)."""
    nlp = redactor.engine.nlp_engine.nlp["en"]
    planted = caught = 0
    for e in examples:
        doc = nlp(e.text)
        spans = [(ent.start_char, ent.end_char) for ent in doc.ents if ent.label_ in ("FAC", "GPE", "LOC")]
        for p in e.planted:
            if p.type == "ADDRESS":
                planted += 1
                caught += _covered(e.text, p.start, p.end, spans)
    return {"planted": planted, "caught": caught, "recall": round(caught / planted, 4) if planted else None}


def report(model: str, examples: list[Example] | None = None) -> dict:
    examples = examples or make_examples()
    full = get_redactor(model)
    patterns_only = get_redactor(model, use_names=False)
    out = score(examples, full)
    po = score(examples, patterns_only)["per_type"]
    out["model"] = model
    out["patterns_only_recall"] = {t: po[t]["recall"] for t in TYPES if t != "NAME"}
    out["address"] = {"pattern": out["per_type"]["ADDRESS"]["recall"],
                      "language_model": address_by_language_model(examples, full)}
    out["gate"] = {t: out["per_type"][t]["recall"] == 1.0 for t in GATED}
    return out


def markdown(reports: list[dict]) -> str:
    models = [r["model"] for r in reports]
    lines = ["| Type | Planted | " + " | ".join(f"Recall ({m})" for m in models) + " | Right type |",
             "|---|---|" + "---|" * len(models) + "---|"]
    for t in TYPES:
        row = reports[0]["per_type"][t]
        recalls = " | ".join(f"{r['per_type'][t]['recall']:.0%}" for r in reports)
        rt = reports[-1]["per_type"][t]["right_type_share"]
        lines.append(f"| {t} | {row['planted']} | {recalls} | {rt:.0%} |" if rt is not None else
                     f"| {t} | {row['planted']} | {recalls} | - |")
    lines.append("| **All** | " + str(sum(reports[0]["per_type"][t]["planted"] for t in TYPES)) + " | "
                 + " | ".join(f"**{r['overall_recall']:.1%}**" for r in reports) + " | |")
    lines.append("")
    lines.append("Precision (share of redactions that hit planted details): "
                 + ", ".join(f"{r['model']} {r['precision']:.1%} of {r['spans']}" for r in reports) + ".")
    lines.append("Street addresses, pattern vs language model alone: "
                 + "; ".join(f"{r['model']}: pattern {r['address']['pattern']:.0%}, "
                             f"spaCy places {r['address']['language_model']['recall']:.0%}" for r in reports) + ".")
    return "\n".join(lines) + "\n"


def main() -> None:
    from complaint_intel.config import PATHS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["en_core_web_sm", "en_core_web_lg"])
    args = ap.parse_args()
    out_dir = PATHS.artifacts_dir / "privacy"
    out_dir.mkdir(parents=True, exist_ok=True)
    reports, md = [], ""
    for name, seed in SETS.items():
        examples = make_examples(seed=seed)
        rs = [report(m, examples) | {"set": name, "seed": seed} for m in args.models]
        for r in rs:
            (out_dir / f"redaction_{name}_{r['model']}.json").write_text(json.dumps(r, indent=2))
        md += f"### {name.replace('_', '-').capitalize()} set (seed {seed}, {len(examples)} complaints)\n\n" + markdown(rs) + "\n"
        reports += rs
    (out_dir / "redaction_report.md").write_text(md)
    print(md)
    for r in reports:
        if r["false_alarms"]:
            print(f"False alarms ({r['set']}, {r['model']}): " + "; ".join(f"{f['type']} '{f['text']}'" for f in r["false_alarms"][:12]))
        missed = [(t, m["value"]) for t, row in r["per_type"].items() for m in row["missed"]]
        if missed:
            print(f"Missed ({r['set']}, {r['model']}): " + "; ".join(f"{t} '{v}'" for t, v in missed[:20]))
    failed = [f"{t} ({r['set']}, {r['model']})" for r in reports for t, ok in r["gate"].items() if not ok]
    if failed:
        raise SystemExit("Redaction gate failed, recall below 100% for: " + ", ".join(failed))


if __name__ == "__main__":
    main()
