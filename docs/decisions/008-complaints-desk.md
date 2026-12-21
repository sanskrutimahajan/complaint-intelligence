# ADR 008: Complaints-desk dashboard

> **Update, 2026-12-21:** sign-in replaced the typed reviewer name, and the browser no longer calls the API directly, so the CORS and `NEXT_PUBLIC_API_URL` rows below are superseded. See [ADR 010](010-sign-in-and-roles.md).

**Status:** accepted, 2026-12-21. Replaces the first version of this record, which chose Streamlit.

## Context

Phase 3 adds the screen an analyst works from: the review queue, the case file with a confirm-or-correct form, an audit log, a form to route a complaint by hand and a page about the model. The questions were which framework, how the dashboard reaches the data, what the API must add, and how to make a demo that looks like real work without inventing records.

A Streamlit version was built first. The approved design then asked for things Streamlit can't do well: a deadline rail where each complaint is a clickable mark, a queue table whose rows are buttons, a row that slides out after a review, the selected complaint in the URL, and exact control of type, colour and focus rings.

## Decisions

| Choice | Decision | Why | Alternative rejected |
|---|---|---|---|
| Framework | Next.js (App Router) with TypeScript and Tailwind, in `dashboard/` | The design needs custom components (the deadline rail), real tables and buttons for keyboard and screen-reader users, URL state (`/?id=2481930`) and design tokens applied exactly. TypeScript types mirror the API responses. | Streamlit: fast for a data tool, but its widgets can't express the rail, clickable rows or the slide-out, and its focus and colour handling are fixed. |
| Rendering | Client components that call the API from the browser; pages are static shells | The queue changes with every review, so there is nothing useful to pre-render. Keeps one data path (browser to API) and lets the dev server run without the API. | Server components fetching per request: a second network path to secure and a page that fails entirely when the API is down. |
| How the dashboard gets data | HTTP to the FastAPI service only (`src/lib/api.ts`), never the model or SQLite directly; 8-second timeout | The demo exercises the same code path as production: validation, the routing policy and the audit log. One place for timeouts and error wording ("Can't reach the routing service at ... Start it with `make serve`."). | Reading SQLite from Next.js: two writers to one database and a demo that skips the API. |
| CORS | The API allows only the dashboard's origin (`DASHBOARD_ORIGIN`, default `http://localhost:3000`), GET and POST, `Content-Type` only | The browser calls the API directly, so the API has to allow it, and nothing else. | `allow_origins=["*"]`: any page a reviewer opens could read the queue. |
| Complaint text | New `complaints` table written by `/route` | Reviewers have to read the complaint to decide. A bank would store a reference to its own complaint record instead; acceptable here only because CFPB narratives are public and redacted. | Passing text with every queue request from another system: there is no other system in this project. |
| What a decision records | The model's version, the runner-up product and its confidence, and each risk score with the threshold it was compared to | The case file shows "Next: Checking or savings account, 0.31" and "Older American score 0.47, above the 0.34 threshold". Storing them at decision time means the record still explains itself after the model or thresholds change. | Recomputing them when the page opens: the explanation would describe the current model, not the one that decided. |
| Repeated `/route` calls | Idempotent per complaint ID: the same ID and text return the existing decision (`duplicate: true`); the same ID with different text is a 409 | Retries from any client (a timeout, a re-run seed script) must not create a second decision or a second review task. | Deduplicating only in the seed script: leaves real clients able to double-log. |
| New endpoints | `/queue` (risk-flagged first, then by due date), `/stats`, `/products`, `/model`, `/audit` with filters, paging and `?format=csv`, `/audit/corrections` | Everything a page shows comes from the API, computed over the whole log. Sorting the queue in the API means every client sees the same order. | Computing stats in the browser from `/audit`: wrong once the log outgrows one page. |
| Review actions | "Confirm {product}" (keeps the prediction) and "Save correction", enabled only when the product changed | Makes the analyst's intent explicit, so "corrected" in the audit log means a deliberate change, not a dropdown left as it was. | One "Save" button: can't tell a confirmation from an accidental save. |
| Flag sentence | "The complaint suggests the customer is 62 or older." instead of the design's "Customer reported age 62 or older." | The flag is a model score on the text, not a field the customer filled in. Saying "reported" would overstate what the system knows. | The design's wording. |
| Demo data | `scripts/seed_demo.py` (`make seed`): a product-stratified sample of about 300 test complaints, routed through the API; about a third of the review items are reviewed using the CFPB's recorded product as the answer | Gives the queue, audit log and corrections table realistic content, made only from real complaints and real labels. | Synthetic complaints: would make the demo look better than the model is. |
| Demo dates | Each complaint's date received is moved into the last 18 days (fixed per complaint ID); channel is recorded as "Web" | The real dates are from 2025, so every due date would be long past. The CFPB data has no channel column. Only dates change; text and labels are the CFPB's. | Real dates: a queue where everything is "Overdue 340 days". |
| Accessibility | Every status is text; colour only reinforces it. Contrast at least 4.5:1, visible labels, 44px targets, a visible focus ring, the rail described in words (`role="img"`), no motion with reduced-motion settings | Usable by keyboard, screen reader and colour-blind analysts. | Coloured marks and badges alone. |
| Tests | Vitest and Testing Library for the logic and components in CI; one Playwright smoke test run by hand against the running stack | Unit tests cover the rules that matter (rail position, overdue bin, queue order, response text, the correction button, row removal) without a server. The smoke test needs the API, a trained model and seeded data, which CI doesn't have. | Playwright in CI: would need the 1 GB dataset and a trained model in every run. |

## Consequences

- The API now holds complaint text, so the audit database is personal data in a real deployment: it would need the bank's retention and access controls.
- Identity is a typed name, remembered for the browser session; a real deployment would take it from single sign-on.
- Two toolchains (Python and Node) in one repository, and two CI jobs.
- `NEXT_PUBLIC_API_URL` is fixed at build time, so the Docker image is built for one API address.
