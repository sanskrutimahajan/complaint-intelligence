# ADR 011: Personal data in complaint text

**Status:** accepted, 2026-12-21. Part 1: redaction. Part 2: encryption at rest and the access log page. Part 3: retention.

## Context

A complaint arrives as free text, and people write anything into it: card numbers, SSNs, account numbers, their address. The CFPB removes these before publishing, which is why this project could use public narratives at all. A bank's own intake gets the text **before** anyone has removed anything.

Until now the service stored the text exactly as sent and gave it to the model. This part makes redaction the first step for any text that comes in.

## What happens to text now

```
intake text ──► redact (typed placeholders) ──► clean ──► stored, shown, audited     e.g. "card [CARD_NUMBER]"
                                                     └──► model_input ──► models     e.g. "card [REDACTED]"
```

- **Redacted on the way in, in the live service.** `POST /route`, `POST /route/preview` and reviewers' notes all go through `_protect` before anything else is done with them.
- **The original text is never stored.** Only the redacted version is written to the database. A test plants a full set of personal details, routes the complaint, and searches every table and the raw database file (including SQLite's side files) for each value.
- **No model sees personal details.** Models get the redacted text, so the same would hold for a hosted model if the production router ever became one. A test watches what the router, the risk flagger and the database receive, checks that storing comes before scoring, and blocks the network during the request: the live path makes no outside call at all. Gemini is used only in the offline evaluation, on public CFPB narratives the CFPB has already redacted, and that sample is unchanged.

## Decisions

| Choice | Decision | Why | Alternative rejected |
|---|---|---|---|
| Framework | Microsoft Presidio's analyzer, with our own recognizers for most types. | Presidio handles running recognizers and the spaCy pipeline; owning the recognizers means we know exactly what each one matches and can test it. | Presidio's built-in recognizers only: their account-number rule is a bare digit run with low confidence, and they have no street-address recognizer. |
| Card numbers | 13 to 19 digits, plain or grouped with spaces or dashes, that pass the **Luhn check**. | The Luhn check rejects about 90% of random digit runs, so dates and amounts don't trip it. | Prefix lists per card network: miss new ranges. |
| SSNs | `ddd-dd-dddd` or `ddd dd dddd` always; nine plain digits only after "SSN", "social security", "ITIN" or "tax ID". Numbers the SSA never issues (area 000 or 666, group 00, serial 0000) are skipped. The 9xx area is kept: those are ITINs, just as sensitive. | Nine plain digits with no context could be anything, including a routing number. | Redacting every nine-digit number as an SSN: mislabels routing and account numbers. |
| Routing numbers | Nine digits passing the **ABA checksum**, after "routing", "ABA", "RTN" or "transit". | The checksum plus context keeps them apart from SSNs and account numbers. | |
| Account numbers | 6 to 17 digits (dashes allowed) after account words ("account", "acct", "checking", "loan", "card", ...), unless shaped like a phone number; **and** any run of 10 to 17 digits even without context. | People write account numbers in many ways. A long digit run with no context is almost always an account-like number, and missing one costs more than redacting a reference number. Short numbers without context ("case #4417823") and the last four digits of a card ("ending in 4821") are kept. | Context-only: misses "statements for 58392017461". |
| Phones, emails | Phones: U.S. formats with separators, or ten digits after "call", "phone", "cell" and similar. Emails: Presidio's recognizer. | | |
| Street addresses | Our own pattern: house number, optional direction, one to four capitalised or numbered street words, a street type ("Drive", "Ave", ...), optional unit, optional ", City, ST 12345"; and P.O. boxes. Lowercase addresses count only right after address words ("I live at", "mailed to"). | spaCy has no street-address entity. Its place entities find cities, not street lines: on our synthetic set they cover **3%** of street addresses with the small model and **28 to 30%** with the large one, against **100%** for the pattern. The context rule for lowercase avoids matching "30 days on the road". | spaCy place entities: measured above, too weak. A case-insensitive pattern everywhere: false alarms on ordinary phrases. |
| Names | spaCy's person entities through Presidio. A list of company names spaCy tends to call people ("Wells Fargo", "Capital One", ...) is never redacted as a name. | Names have no pattern; a language model is the only practical option. | |
| Which spaCy model | **Large** (`en_core_web_lg`) in the service and the Docker image; **small** (`en_core_web_sm`) in tests and CI, set by `CI_SPACY_MODEL`. | The large model finds names better (100% vs 95% on the tuning set) but is a ~400 MB download. Card numbers and SSNs are pattern-based, so the CI gate means the same thing on either model; a test checks it again with the name finder switched off. | Large everywhere: slow CI for no change in the gated types. |
| Model download | Never at run time. Presidio downloads a missing spaCy model by itself; the redactor refuses instead, and the service won't start without it. Models are installed ahead of time (`make spacy-models`, the Docker build, a cached CI step). | A service handling bank data shouldn't fetch code from the internet at start-up, and a failed download shouldn't mean running without redaction. | Presidio's default auto-download. |
| Placeholders | Typed for display and the audit log: `[CARD_NUMBER]`, `[SSN]`, `[ACCOUNT_NUMBER]`, `[ROUTING_NUMBER]`, `[PHONE]`, `[EMAIL]`, `[NAME]`, `[ADDRESS]`. The CFPB's own redaction stays `[REDACTED]`. The desk shows each as a small labelled chip ("card number"). | A reviewer can see what was there without seeing it. | One `[REDACTED]` for everything: hides whether the complaint even mentioned a card. |
| Train/serve match | Models see every typed placeholder as `[REDACTED]` (`model_input`). A test checks that model input never contains a typed placeholder. | Training text only ever had `[REDACTED]` (the CFPB's XXXX). Typed placeholders would be words the model never saw. | Retraining on typed placeholders: the training data has none. |
| Failure mode | If redaction can't run, the service doesn't start. | Never fall back to storing raw text. | |

## Results

**Synthetic complaints.** Two sets of 100, each with about 350 planted details plus decoys that must stay (money, dates, case numbers, last four digits, bank names, cities). Every planted value is one that can't belong to a real person: card networks' published test numbers, SSN-shaped numbers in a never-issued range, 555-01xx phone numbers, and `example.com` emails. The **tuning** set (seed 7) was used while writing the recognizers; the **held-out** set (seed 2027) was not looked at until they were done. `make redaction-report` rebuilds this.

| Type | Recall, tuning (small / large) | Recall, held-out (small / large) |
|---|---|---|
| Card numbers | 100% / 100% | 100% / 100% |
| SSNs | 100% / 100% | 100% / 100% |
| Routing numbers | 100% / 100% | 100% / 100% |
| Account numbers | 100% / 100% | 100% / 100% |
| Emails | 100% / 100% | 100% / 100% |
| Phones | 100% / 100% | 100% / 100% |
| Street addresses | 100% / 100% | 100% / 100% |
| Names | 95% / 100% | 100% / 100% |
| **Precision** | 100% / 98.3% | 100% / 98.9% |

Every find had the right type. The large model's false alarms were all one word: the verb "Reach" at the start of a sentence, taken for a name.

Read these numbers with care:
- Both sets come from the same sentence templates, so the held-out set tests new values, not new wording. Real complaints are messier.
- The lowercase-address rule was added after seeing it fail on the tuning set, so the tuning-set address figure is optimistic. The held-out figure is the fairer one.

**The CI gate:** card and SSN recall must be 100% on both sets, with names on and off. CI runs it as its own step (`python -m complaint_intel.privacy.evaluate --models en_core_web_sm`) and again in the test suite.

**Real complaints.** On 1,000 real CFPB test narratives, already redacted by the CFPB, the large model touched 75 (7.5%). It found no numbers at all, so the number recognizers raised no false alarms on real text. It made 125 name finds, nearly all false alarms: company names (SoFi, Huntington, e-OSCAR) and words such as "Proof". On 3,000 real narratives, redaction changed 228 texts. The router's top product stayed the same for 99.8% of complaints, and accuracy moved from 83.33% to 83.30% (one complaint). Median redaction time is 48 ms per complaint (95th percentile 195 ms) with the large model.

## Trade-offs accepted

- **Name false alarms over name misses.** 311 of 389 name finds on real text were single words, mostly company names. Dropping single-word names would cut most false alarms, but it would also let first names through ("a rep named John"). The routing cost of the false alarms is one complaint in 3,000, so recall wins.
- **Long reference numbers get redacted.** A 10+ digit claim or ticket number is treated as an account number. That loses a little detail for reviewers but never exposes an account.
- **Lowercase names are hard.** The small model misses "teresa rodriguez"; the large one catches it here, but neither is reliable on lowercase text.

## Part 2: encryption at rest

Redaction removes what we can recognise; the rest of the complaint is still personal. So stored complaint text and reviewer notes are encrypted field by field.

| Choice | Decision | Why | Alternative rejected |
|---|---|---|---|
| What is encrypted | `complaints.text` and `reviews.note`, each value on its own. Decisions, products, dates and flags stay in the clear. | Those two fields are the free text. The rest is what the queue, the statistics and the audit filters query; encrypting it would break SQL filtering for little gain. | Whole-database encryption (SQLCipher): protects the file, but one key unlocks everything, and it needs a different SQLite build. A bank's disk encryption does that job underneath anyway. |
| How | Fernet (`cryptography`): AES-128-CBC with an HMAC-SHA256 tag and a fresh random IV per value. | A well-reviewed recipe with no knobs to get wrong. The tag means a changed value fails to read instead of reading wrong; the random IV means the same text never gives the same ciphertext. | Hand-assembled AES-GCM: more ways to make a mistake (nonce reuse) for no benefit here. |
| Keys | `TEXT_ENCRYPTION_KEYS` in the environment, comma-separated, **newest first**. Values are written with the first key; any listed key can read. With no key, the service won't start. | Keys never touch the repo or the database. Listing several keys is what makes rotation possible without downtime. | A key file next to the database: whoever copies one copies both. |
| Rotation | (1) Put a new key first and restart. (2) `make rotate-key` re-encrypts every value with it, row by row, safe while the service runs. (3) Remove the old key and restart. A value no listed key can read is an error ("Was a key removed before `make rotate-key` ran?"), never silently empty. | A bank rotates keys on a schedule and after any suspected leak. | |
| Databases from before encryption | The service refuses to start if any stored text isn't encrypted, and says to run `make rotate-key`, which encrypts it. | No mix of encrypted and clear rows, ever. The local demo database was moved over this way: 300 complaints encrypted, then checked. | Encrypting lazily on read: clear text would sit in the file until someone happened to open it. |
| Old data in the file | SQLite's `secure_delete` is on, so deleted and replaced values are overwritten with zeros. After encrypting clear text, `make rotate-key` also runs `VACUUM`. A test checks the raw file bytes after the migration. | SQLite normally leaves deleted data in free pages, where anyone with the file can read it. Without this, encrypting a row (or a retention delete) would leave the old text behind. | |
| Duplicate check | Sending a complaint again compares the **decrypted** stored text, because two encryptions of the same text never match. | Keeps `/route` idempotent. | A keyed hash of the text next to it: one more thing to rotate. |

What a stolen database file gives: decisions, products, dates and who reviewed what, but no complaint text or notes. What a stolen key alone gives: nothing, without the file.

### Who has seen what

The access log (ADR 010) is now a page for auditors (**Access log** in the header). It shows when, who and their role, what happened (text viewed, request, sign-in, failed sign-in, lockout, sign-out), which complaint, allowed or refused and why, and from which address. Auditors can filter by event, result, username or complaint, and clicking a complaint number shows its whole history. A call about one complaint (`/audit/{id}`, `/review/{id}`) now records the complaint even when it is refused, so "who tried to open this complaint" has an answer too.

Tests cover:
- an encryption round trip, and a fresh ciphertext every time;
- no complaint words anywhere in the database file;
- the wrong key can't read, and tampering is detected;
- no key means no service;
- rotation: after it, the new key alone reads everything and the old key alone reads nothing;
- clear text is refused until encrypted, and leaves no trace in the file;
- the access log records both views of and refusals for a single complaint.

## Part 3: retention

Personal data shouldn't be kept longer than needed. The decision record should be kept, because examiners ask about old decisions.

| Choice | Decision | Why | Alternative rejected |
|---|---|---|---|
| What is deleted | The complaint text and any reviewer notes on it. | Those are the free text, where personal data lives. | Deleting whole records: the audit trail would have holes. |
| What stays | Every decision (product, confidence, flags, reasons, action, due date, status) and every review (who, when, which product). The complaint ID stays as the link to the bank's own case record. | The audit question "why was this routed there, and who confirmed it" can still be answered after the text is gone. | |
| How long | `RETENTION_DAYS`, default 365, counted from when the service stored the complaint. | A bank sets the number from its own retention schedule; 365 is a placeholder, not advice. | Counting from the review date: closer to "case closed", but auto-routed complaints have no review. |
| Complaints still waiting | Skipped and counted ("Skipped 3 still waiting for review"). | Someone still has to read it to decide. A complaint waiting a year is a problem the count should surface, not hide by deleting its text. | Deleting regardless: a reviewer would open an empty case. |
| How deleted | The text is set to NULL with `text_deleted_at` and `text_deleted_reason` ("Text deleted under retention policy (365 days)."). Because `secure_delete` is on (part 2), the old ciphertext is overwritten with zeros, not left in a free page; a test checks the file's bytes. | The deletion is real, and the record says when and why. | Deleting only the encryption key for old data (crypto-shredding): elegant, but needs a key per period, more than a demo should carry. |
| On record | Each deletion is written to the access log (event `retention`, role `system`), and the audit log, CSV and case file show "Text deleted under retention policy on Dec 22, 2027." | An auditor can see what went, when and under which rule. | |
| Sending it again | If the intake service re-sends a complaint whose text was deleted, the existing decision is returned and the text is not stored again. | Retention can't be undone by a retry. | |
| Running it | `make retention` (`DRY=1` to preview). Not scheduled here. | When and how often it runs is part of a bank's retention schedule, and scheduling is a deployment decision. | A cron entry in the repo. |
| Old databases | Databases made before retention declared the text column `NOT NULL`. On start-up the table is rebuilt once to allow deleted text, keeping every row and column. | SQLite can't drop a constraint in place. | |

Tests cover:
- old text deleted, with decisions and reviews unchanged field by field;
- complaints still waiting are skipped, and recent ones are kept;
- a dry run changes nothing, and a second run finds nothing;
- each deletion appears in the access log;
- the old ciphertext is gone from the file;
- a shorter policy reaches further back;
- re-sending a complaint doesn't bring its text back;
- old databases are migrated;
- the API, CSV and dashboard show the deletion.

## What a bank still owns

- Recall checked on its own complaints, with its own staff labelling a sample. Synthetic sets only show the recognizers work on the forms we wrote.
- Recognizers for its own identifiers (member numbers, loan IDs in its format), added the same way.
- Whether reviewers may see any of the original text. Here they never can, because it isn't kept.
- **Key management:** keys held in its key-management service or HSM and fetched at start-up instead of an environment variable, its own rotation schedule, and envelope encryption if it wants a key per tenant or per year.
- **Its retention schedule:** the number of days, when the clock starts (receipt, closure, last contact), legal holds that must stop deletion for specific complaints, and how long the access log itself is kept.
- Shipping the access log to its own log system and alerting on patterns (one user opening hundreds of complaints).
