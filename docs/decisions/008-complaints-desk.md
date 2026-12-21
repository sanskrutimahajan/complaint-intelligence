# ADR 008: Complaints-desk dashboard

**Status:** accepted, 2026-12-21

## Context

Phase 3 adds the screen an analyst works from: the review queue, decision details with a confirm-or-correct form, an audit log and a page about the model. The questions were how the dashboard reaches the data, what the API must add, and how to make a demo that looks like real work without inventing records.

## Decisions

| Choice | Decision | Why | Alternative rejected |
|---|---|---|---|
| How the dashboard gets data | HTTP to the FastAPI service only (`app/api_client.py`), never the model or SQLite directly | The demo exercises the same code path as production: validation, the routing policy and the audit log. One place for timeouts and error wording. | Importing `AuditLog` in Streamlit: faster to write, but two writers to one database and a demo that skips the API. |
| Framework | Streamlit, multipage via `st.navigation` | A data-heavy internal tool in Python, testable with `AppTest`; no separate frontend build. | React: better for a product, too much for an internal analyst tool in this project. |
| Complaint text | New `complaints` table written by `/route` | Reviewers have to read the complaint to decide. A bank would store a reference to its own complaint record instead; acceptable here only because CFPB narratives are public and redacted. | Passing text with every queue request from another system: there is no other system in this project. |
| Repeated `/route` calls | Idempotent per complaint ID: the same ID and text return the existing decision (`duplicate: true`); the same ID with different text is a 409 | Retries from any client (a timeout, a re-run seed script) must not create a second decision or a second review task. | Deduplicating only in the seed script: leaves real clients able to double-log. |
| New endpoints | `/queue` (with text, dates, days left), `/products`, `/stats`, `/model` | Everything a page shows comes from the API; `/stats` also returns corrections by product so the audit page doesn't need to download the whole log. `/model` returns a content hash of the model file as its version. | Computing stats in the dashboard from `/audit`: wrong once the log outgrows one page. |
| Review actions | Two buttons: "Confirm product" (keeps the prediction) and "Correct product" (uses the dropdown, must differ) | Makes the analyst's intent explicit, so "corrected" in the audit log means a deliberate change, not a dropdown left as it was. | One "Save" button: can't tell a confirmation from an accidental save. |
| Demo data | `scripts/seed_demo.py` (`make seed`): a product-stratified sample of about 300 test complaints, routed through the API; about a third of the review items are reviewed using the CFPB's recorded product as the answer | Gives the queue, audit log and corrections summary realistic content, made only from real complaints and real labels. | Synthetic complaints: would make the demo look better than the model is. |
| Demo dates | Each complaint's date received is moved into the last 19 days (fixed per complaint ID) | The real dates are from 2025, so every due date would be long past. Only dates change; text and labels are the CFPB's. | Real dates: a queue where everything is "Overdue by 340 days". |
| Accessibility | Every status is text ("Overdue by 3 days", "Risk flag: Older American"); colour only reinforces it | Readable for colour-blind analysts and in both themes. | Coloured badges alone. |

## Consequences

- The API now holds complaint text, so the audit database is personal data in a real deployment: it would need the bank's retention and access controls.
- Identity is a typed name; a real deployment would take it from single sign-on.
- The dashboard shows at most the latest 500 decisions in the audit table; stats and corrections are computed over the whole log by the API.
