# ADR 002: One product label set across the CFPB rename

**Status:** accepted, 2026-12-21

## Context

The routing label is CFPB's **Product**. On **2023-08-25**, CFPB renamed several products in one cutover. Every complaint before that date uses the old names, and every complaint from that date on uses the new ones. The window is 2023–2025 and the split is by time, so:

- Training (Jan 2023 – Apr 2025) contained 14 labels.
- Validation and test (Apr 2025 – Dec 2025) contained only 11.

A model trained on the raw labels would waste probability mass on three names that can never be correct at test time. It would also split one team's complaints across two labels.

## Options considered

| Option | What happens | Verdict |
|---|---|---|
| Keep raw labels | 3 dead classes; e.g. credit card complaints are split between "Credit card or prepaid card" and "Credit card" | Rejected: guaranteed errors and misleading per-class F1 |
| Start the window at 2023-08-25 | Only current names, no mapping | Rejected: drops ~8 months, about 213K complaints, for no gain, since the mapping is exact |
| **Map old names to current names by (product, sub-product)** | One consistent 11-label set | **Chosen** |

## Mapping

The mapping lives in `data/schema.py:PRODUCT_RENAMES` and is tested in `tests/test_prepare.py`.

| Old product | Sub-product | Current product |
|---|---|---|
| Credit reporting, credit repair services, or other personal consumer reports | Credit repair services | Debt or credit management |
| Credit reporting, credit repair services, or other personal consumer reports | any other | Credit reporting or other personal consumer reports |
| Credit card or prepaid card | General-purpose credit card or charge card, Store credit card | Credit card |
| Credit card or prepaid card | any other (prepaid, gift, payroll, government benefit, student prepaid) | Prepaid card |
| Payday loan, title loan, or personal loan | any | Payday loan, title loan, personal loan, or advance loan |

The sub-product splits follow how the new scheme files the same sub-products. For example, after the cutover, "Credit repair services" appears only under "Debt or credit management". So the mapping copies CFPB's own reclassification rather than inventing one.

## Duplicate texts

After the redaction tokens are collapsed, **1,138,101** complaints in the window have the exact same text as an earlier complaint. These are mostly mass-submitted template letters, largely credit-reporting disputes.

Only the first copy is kept, for two reasons:

- Template copies would make "credit reporting" look easier than it is.
- Keeping the first occurrence means no test complaint repeats a training complaint word for word, so there's no leakage through duplicates.

**Trade-off:** the test set under-represents template volume, so its class mix differs from raw intake. This goes in the README limitations. Near-duplicates (templates with small edits) are not removed.

## Result

From `data/processed/data_card.json`:

- 1,335,650 complaints kept
- 212,578 relabelled
- 11 products in every split

## Revisit if

- CFPB renames products again within a chosen window.
- Near-duplicate templates turn out to inflate scores. Check this by comparing per-class F1 with and without MinHash deduplication.
