# ADR 010: Sign-in, roles and who-saw-what

**Status:** accepted, 2026-12-21. Replaces the typed reviewer name and the browser-to-API CORS setup from [ADR 008](008-complaints-desk.md).

## Context

Until now anyone who could open the desk could do anything: read every complaint, review, and send complaints into the audit log. The reviewer typed their own name, so the audit log recorded whatever was typed. A bank would not accept either. Complaint text is personal data, a review is a regulated decision, and an examiner will ask two questions: who decided this, and who has seen this customer's complaint.

This ADR covers who can sign in, what each role may do, how the session is kept safe in the browser, and what gets logged. Redaction (B2) and encryption at rest (B3) are in ADR 011.

## Roles and permissions

Four callers. Three are people who sign in; the fourth is the bank's intake system, which sends complaints in.

| Endpoint | Intake service (API key) | Analyst | Supervisor | Auditor |
|---|---|---|---|---|
| `POST /route`: send a complaint for routing (stores it) | yes | no | no | no |
| `POST /route/preview`: try the router, stores nothing | no | yes | yes | no |
| `GET /queue`: the review queue, with text | no | yes | yes | no |
| `POST /review/{id}` | no | yes | yes | no |
| `GET /audit`, `/audit/{id}`, CSV download | no | no | yes | yes (read-only) |
| `GET /stats`, `/audit/corrections` | no | no | yes | yes |
| `GET /access-log` | no | no | no | yes |
| `GET /products`, `/model`, `/channels`, `/auth/me` | no | yes | yes | yes |
| `GET /healthz`, `/auth/options` | public | public | public | public |

The table lives in one place in the code (`PERMISSIONS` in `service/auth.py`). `tests/test_auth.py` calls every endpoint as every caller, plus an anonymous one, and checks each cell.

**Analysts see every waiting complaint, because there is no assignment.** The brief asks that analysts see "their own assigned plus unassigned" complaints. Assigning complaints to people is not built, so every complaint is unassigned and an analyst's queue is the whole queue. This is intended, not a bug. When assignment is built, the queue filter goes in `GET /queue`, and the permission test gets one more case.

## Decisions

| Choice | Decision | Why | Alternative rejected |
|---|---|---|---|
| Who has accounts | A `users` table: username, display name, role, argon2id password hash. No sign-up endpoint. Demo accounts (one per role) are created at start-up only for roles whose `DEMO_<ROLE>_PASSWORD` is set in the environment. | A bank creates accounts in its own identity system, never through the app. No password is in the repo. | Seeding fixed demo passwords in code: they would leak with the repo. |
| Password hashing | argon2id (`argon2-cffi` defaults), and passwords of at least 12 characters. | argon2id is the current OWASP first choice; it is slow on purpose and resists GPU guessing. | bcrypt is fine too, but it truncates passwords at 72 bytes. Plain SHA-256: far too fast to guess against. |
| Session token | OAuth2 password flow (`POST /auth/token`) returns a signed JWT (HS256) carrying user, role, session ID and expiry. Each session also has a row in `sessions`, checked on every request. | The signature makes a tampered or forged token fail cheaply. The session row makes **sign-out real**: `POST /auth/logout` revokes it, and the same token is refused from then on, even before it expires. | Stateless JWT alone: it can't be revoked, so "sign out" would only forget the token in the browser. |
| Session length | 30 minutes (`AUTH_SESSION_MINUTES`), no refresh token. Then you sign in again. | Short sessions limit what a stolen cookie or an unlocked screen can do. 30 minutes is within the 30 to 60 asked for. | Long sessions with refresh tokens: more moving parts, and banks set their own session policy through SSO anyway. |
| Where the browser keeps the token | In an **httpOnly** cookie (`cd_session`, `SameSite=Strict`, `Secure` over HTTPS), set by the dashboard's own server (Next.js route handlers under `/api/auth/`). The token is never in a response body the page can read, and never in localStorage. | Page scripts can't read an httpOnly cookie, so an injected script can't steal the session. | localStorage: any script on the page can read it. |
| Who talks to the API | Only the dashboard's server. The browser calls `/api/...` on the desk itself; a catch-all route handler adds the bearer token from the cookie and forwards the call to `API_URL`, which is read at run time on the server. **CORS is removed** from the API. | With no browser calling the API, nothing needs to be allowed cross-origin, so a page on another site can't read the API whatever else goes wrong. The API address is also no longer built into the browser code. | Keeping CORS and sending the token from the browser: the token would have to be readable by the page. |
| CSRF | Anything that changes data (reviews, sign-out) must carry an `X-CSRF-Token` header matching the `cd_csrf` cookie, and its `Origin` must be the desk's own. The CSRF cookie is random per session and readable by the page (it has to echo it back). Sign-in and demo sign-in check `Origin` as well. All cookies are `SameSite=Strict`. | Another site can make a browser send our cookies, but it can't read our CSRF cookie to put it in the header. SameSite=Strict already blocks most of this; the token covers older browsers and same-site subdomains. The sign-in check stops another site from signing a reviewer into an attacker's account. | SameSite alone: browsers' handling varies, and a cookie flag is a weak only defence for a regulated action. |
| Guessing passwords | Two limits. **Rate limit:** 10 sign-in attempts per client address per 5 minutes, then HTTP 429. **Lockout:** 5 wrong passwords in a row lock the account for 15 minutes (HTTP 423, "Try again in N minutes"). Unknown usernames are counted and locked the same way and checked against a dummy hash, so the answer and its timing don't reveal which usernames exist. Demo sign-in is rate-limited too. | The rate limit slows one address trying many accounts; the lockout slows many addresses trying one account. | Lockout only: a single address could try one password across every account. Permanent lockout: anyone could lock a reviewer out for good. |
| Lockout trade-off | Someone who knows a username can lock that person out for 15 minutes. | Accepted for a demo: short, and logged. A bank's SSO has its own protections (MFA, risk checks). | No lockout: unlimited guessing from many addresses. |
| Real client address | The dashboard forwards `X-Forwarded-For`. The API trusts it only from addresses in `AUTH_TRUSTED_PROXIES` (default: localhost; Docker Compose adds its private networks). | Without this, every browser shares the dashboard's address and one person's typos would throttle everyone. Trusting it from anywhere would let a caller fake its address to dodge the limit. | Trusting the header always. |
| Rate-limit state | Kept in memory in the API process. Failures and lockouts are in SQLite. | Enough for one API process. | Redis: one more service for a demo. With several API processes the per-address limit would need shared storage. |
| Intake service | `POST /route` needs `X-API-Key` matching `INTAKE_API_KEY` (compared in constant time). Signed-in people get 403 there. | Creating complaint records is a system-to-system job. If reviewers could post complaints, anyone at the desk could put made-up complaints into the audit log. | Letting analysts call `/route`. |
| "Try the router" page | Became `POST /route/preview`: same model, rules and answer, but it stores nothing and returns `stored: false`. Analysts and supervisors may use it. | Reviewers still get to see how the router treats a piece of text without the right to create records. | Dropping the page. |
| Reviewer identity | Taken from the session: the review stores the reviewer's display name and their `reviewer_username`. Any `reviewer` in the request body is ignored, and the form no longer has a name field. | The audit log has to say who decided, and a typed name proves nothing. Reviews made before this change keep their typed name and have no username. | A name field checked against the login: two sources for one fact. |
| Who saw which complaint | The `access_log` table records user, role, time, endpoint, complaint ID, and allowed or denied. It records every denied request, every sign-in, failed sign-in and lockout, and **every view of complaint text**: `GET /queue` writes one row per complaint it returns, and `GET /audit/{id}` writes one row. The audit **list** (`GET /audit`) no longer returns text at all, so text is only seen in ways that get logged. The CSV has no text either. | A bank must be able to answer "who has seen this customer's complaint". | Logging only one row per request: it wouldn't say which complaints were seen. |
| Public demo | `DEMO_MODE=1` shows "Try as analyst / supervisor / auditor" on the sign-in page; `POST /auth/demo` signs in as that demo account with no password. With demo mode off, the endpoint returns 404 and the buttons are hidden. `make demo-reset` clears complaints, decisions, reviews, sessions and the access log, keeps the accounts, and re-seeds. It refuses to run unless `DEMO_MODE` is on. | Visitors can try every role without accounts. The demo resets to a known state. | Publishing demo passwords on the page. |
| Scheduling the reset | Not scheduled. A nightly reset on a hosted demo is set up when the demo is deployed (Phase 4), with the owner's agreement. | Scheduled jobs are a deployment decision. | A cron entry in the repo. |
| Signing secret | `AUTH_SECRET` from the environment (`.env`, never committed). If it is missing, the API makes a random one at start-up and warns: everything works, but a restart signs everyone out. | Safe default for a laptop, loud enough not to ship by accident. | A default secret in code: anyone with the repo could forge tokens. |

## Consequences

- The dashboard now has a server side (route handlers and `proxy.ts`, which sends signed-out page requests to `/login?next=...`). The proxy only redirects; the API checks the session and role on every call.
- Each role lands on its own home page: analysts and supervisors on the review queue, auditors on the audit log. The header shows the user's name and role, links only to pages the role may use, and has **Sign out**.
- Analysts can't see desk statistics, so their queue heading counts the queue itself and leaves out the "routed without review today" share.
- `make seed` now routes with the intake key and reviews as the demo analyst and supervisor, signed in like anyone else.
- Tests: the full permission table; reviewer from the login; sign-out ends the session; forged and tampered tokens; rate limit and lockout; the cookie flags, CSRF checks and cookie clearing in the dashboard's route handlers; and two Playwright runs (supervisor review flow with sign-out, and auditor limits).

## What a bank still owns

- **Single sign-on** (OIDC or SAML) with MFA, instead of passwords kept here. The role would come from the bank's directory groups; the permission table and access log stay as they are.
- **Assignment** of complaints to analysts, and the queue filter that goes with it.
- **Central logging:** shipping the access log to the bank's log system (SIEM), with its own retention.
- **Shared rate limiting** across API processes.
