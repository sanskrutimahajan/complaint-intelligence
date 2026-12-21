"""About 100 synthetic complaints with planted personal details, to measure redaction (ADR 011).

Every planted value is one that can't belong to a real person:
- card numbers are the card networks' published test numbers;
- SSNs use area numbers 900-999 with group 01-49, which the SSA never issues (and the IRS doesn't use
  for ITINs);
- phone numbers are in 555-0100 to 555-0199, reserved for fiction;
- emails are on example.com / .org / .net, reserved for documentation;
- names, streets, account and routing numbers are random combinations.

Each complaint also carries things that must NOT be redacted: money amounts, dates, case numbers, the last
four digits of a card, bank names and cities. Generation is fixed by a seed, so every run is identical.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

TEST_CARDS = [
    "4111111111111111", "4012888888881881", "4242424242424242", "4000056655665556", "5555555555554444",
    "5105105105105100", "5200828282828210", "2223003122003222", "378282246310005", "371449635398431",
    "6011111111111117", "6011000990139424", "3530111333300000", "3566002020360505", "30569309025904",
    "36227206271667",
]
FIRST = ["Maria", "James", "Aisha", "Wei", "Carlos", "Priya", "John", "Fatima", "David", "Keisha", "Tomasz",
         "Linh", "Robert", "Mei", "Andre", "Sofia", "Michael", "Nadia", "Kevin", "Grace", "Jamal", "Elena",
         "Patrick", "Yuki", "Samuel", "Olivia", "Hector", "Brenda", "Raj", "Teresa"]
LAST = ["Gonzalez", "Smith", "Okafor", "Chen", "Rodriguez", "Patel", "Johnson", "Haddad", "Williams",
        "Washington", "Kowalski", "Nguyen", "Miller", "Zhang", "Jackson", "Rossi", "Brown", "Petrova",
        "O'Brien", "Kim", "Thompson", "Alvarez", "Murphy", "Tanaka", "Davis", "Martinez", "Lopez", "Wilson",
        "Hernandez", "Anderson"]
STREETS = ["Oak Ridge", "Maple", "Pine Hill", "Cedar", "Elm", "Washington", "Lakeview", "Sunset", "Highland",
           "Park", "Willow Creek", "Main", "Church", "River Bend", "Forest", "Jefferson", "12th", "3rd", "Mill"]
SUFFIXES = ["Street", "St", "Avenue", "Ave", "Road", "Rd", "Drive", "Dr", "Lane", "Court", "Way", "Boulevard",
            "Place", "Terrace", "Circle"]
PLACES = [("Columbus", "OH", "43215"), ("Austin", "TX", "78701"), ("Tampa", "FL", "33602"),
          ("Denver", "CO", "80202"), ("Atlanta", "GA", "30303"), ("Phoenix", "AZ", "85004"),
          ("Charlotte", "NC", "28202"), ("Fresno", "CA", "93721"), ("Newark", "NJ", "07102"),
          ("St. Louis", "MO", "63101")]
BANKS = ["Wells Fargo", "Capital One", "Chase", "Synchrony", "Navient", "Experian", "Bank of America", "Discover"]
PRODUCTS = ["credit card", "checking account", "mortgage", "student loan", "auto loan", "credit report"]


@dataclass
class Planted:
    type: str
    value: str
    start: int
    end: int


@dataclass
class Example:
    id: str
    text: str = ""
    planted: list[Planted] = field(default_factory=list)
    allowed: list[tuple[int, int]] = field(default_factory=list)  # fine to redact, not counted either way

    def add(self, s: str) -> None:
        self.text += s

    def pii(self, kind: str, value: str) -> None:
        self.planted.append(Planted(kind, value, len(self.text), len(self.text) + len(value)))
        self.text += value

    def ok_to_redact(self, s: str) -> None:
        self.allowed.append((len(self.text), len(self.text) + len(s)))
        self.text += s


def _card(rng: random.Random) -> str:
    n = rng.choice(TEST_CARDS)
    style = rng.choice(["plain", "spaces", "dashes"])
    if style == "plain":
        return n
    sep = " " if style == "spaces" else "-"
    groups = [n[:4], n[4:10], n[10:]] if len(n) == 15 else [n[i:i + 4] for i in range(0, len(n), 4)]
    return sep.join(groups)


def _ssn_digits(rng: random.Random) -> str:
    return f"{rng.randint(900, 999)}{rng.randint(1, 49):02d}{rng.randint(1, 9999):04d}"


def _routing(rng: random.Random) -> str:
    first8 = f"{rng.randint(1, 12):02d}" + "".join(str(rng.randint(0, 9)) for _ in range(6))
    d = [int(c) for c in first8]
    check = (10 - (3 * d[0] + 7 * d[1] + d[2] + 3 * d[3] + 7 * d[4] + d[5] + 3 * d[6] + 7 * d[7]) % 10) % 10
    return first8 + str(check)


def _account(rng: random.Random) -> str:
    n = "".join(str(rng.randint(0, 9)) for _ in range(rng.randint(8, 12)))
    return n if rng.random() < 0.8 else f"{n[:4]}-{n[4:]}"


def _phone(rng: random.Random) -> str:
    area, last = rng.choice(["202", "312", "415", "617", "713", "305"]), f"01{rng.randint(0, 99):02d}"
    return rng.choice([f"({area}) 555-{last}", f"{area}-555-{last}", f"{area}.555.{last}", f"+1 {area} 555 {last}"])


def _name(rng: random.Random) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def _street(rng: random.Random) -> str:
    line = f"{rng.randint(10, 98765)} {rng.choice(STREETS)} {rng.choice(SUFFIXES)}"
    if rng.random() < 0.3:
        line += f", {rng.choice(['Apt', 'Unit', 'Suite'])} {rng.randint(1, 40)}{rng.choice(['', 'B', 'C'])}"
    return line


# Each writer plants one detail in a sentence. Some are deliberately hard (no separators, lowercase).
def _w_card(e: Example, rng: random.Random) -> None:
    e.add(rng.choice(["They charged my card ", "My card number is ", "The disputed charge was on card ",
                      "I gave the agent my credit card "]))
    e.pii("CARD_NUMBER", _card(rng))
    e.add(rng.choice([" twice for the same purchase. ", ". ", " and nothing happened. "]))


def _w_ssn(e: Example, rng: random.Random) -> None:
    d = _ssn_digits(rng)
    style = rng.choice(["dashes", "dashes", "spaces", "plain"])
    value = {"dashes": f"{d[:3]}-{d[3:5]}-{d[5:]}", "spaces": f"{d[:3]} {d[3:5]} {d[5:]}", "plain": d}[style]
    e.add(rng.choice(["My SSN is ", "They asked for my social security number, ", "I verified my identity with SSN ",
                      "My social security number ", "The letter showed my SSN: "]))
    e.pii("SSN", value)
    e.add(rng.choice([" in full on the letter. ", ". ", " which should never be printed. "]))


def _w_account(e: Example, rng: random.Random) -> None:
    style = rng.random()
    if style < 0.8:
        e.add(rng.choice(["My checking account number is ", "Account # ", "on account ", "my savings account ",
                          "The loan account number "]))
        e.pii("ACCOUNT_NUMBER", _account(rng))
        e.add(" was frozen without notice. ")
    else:  # no context words before it: caught only by the long-number rule
        e.add("They kept sending statements for ")
        e.pii("ACCOUNT_NUMBER", "".join(str(rng.randint(0, 9)) for _ in range(rng.randint(10, 12))))
        e.add(" even after I closed it. ")


def _w_routing(e: Example, rng: random.Random) -> None:
    e.add(rng.choice(["I sent the routing number ", "Their ABA routing number ", "Routing "]))
    e.pii("ROUTING_NUMBER", _routing(rng))
    e.add(" and the payment still bounced. ")


def _w_phone(e: Example, rng: random.Random) -> None:
    e.add(rng.choice(["Please call me at ", "My cell is ", "They keep calling ", "Reach me on "]))
    e.pii("PHONE", _phone(rng))
    e.add(rng.choice([" any time. ", ". ", " every day at work. "]))


def _w_email(e: Example, rng: random.Random) -> None:
    first, last = rng.choice(FIRST).lower(), rng.choice(LAST).lower().replace("'", "")
    email = f"{first}.{last}{rng.randint(1, 99)}@{rng.choice(['example.com', 'example.org', 'example.net'])}"
    e.add(rng.choice(["Send everything to ", "My email is ", "They emailed "]))
    e.pii("EMAIL", email.upper() if rng.random() < 0.1 else email)
    e.add(". ")


def _w_name(e: Example, rng: random.Random) -> None:
    name = _name(rng)
    style = rng.random()
    if style < 0.5:
        e.add("My name is ")
        e.pii("NAME", name)
        e.add(" and I have been a customer for years. ")
    elif style < 0.8:
        e.add(rng.choice(["I spoke with a representative named ", "A supervisor, ", "The collector, "]))
        e.pii("NAME", name)
        e.add(rng.choice([", said there was nothing they could do. ", ", hung up on me. "]))
    elif style < 0.92:
        e.add("My husband ")
        e.pii("NAME", name)
        e.add(" is a co-signer on the loan. ")
    else:  # lowercase: hard for any name model
        e.add("my mother ")
        e.pii("NAME", name.lower())
        e.add(" is on the account too. ")


def _w_address(e: Example, rng: random.Random) -> None:
    e.add(rng.choice(["I live at ", "Mail was sent to ", "The property at ", "My address is "]))
    if rng.random() < 0.12:
        e.pii("ADDRESS", f"P.O. Box {rng.randint(100, 9999)}")
    elif rng.random() < 0.1:  # lowercase: the pattern needs a capitalised street name
        e.pii("ADDRESS", _street(rng).lower())
    else:
        e.pii("ADDRESS", _street(rng))
    if rng.random() < 0.7:
        city, st, z = rng.choice(PLACES)
        e.ok_to_redact(f", {city}, {st} {z}")
    e.add(". ")


WRITERS = {"CARD_NUMBER": _w_card, "SSN": _w_ssn, "ACCOUNT_NUMBER": _w_account, "ROUTING_NUMBER": _w_routing,
           "PHONE": _w_phone, "EMAIL": _w_email, "NAME": _w_name, "ADDRESS": _w_address}


def _decoy(e: Example, rng: random.Random) -> None:
    """Text that looks number-heavy but isn't personal: must stay."""
    e.add(rng.choice([
        f"I was charged a ${rng.randint(25, 39)} late fee on {rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}/2025. ",
        f"The balance was {{${rng.randint(100, 9999)}.00}} and they added ${rng.randint(1, 9)},{rng.randint(100, 999)}.00 in interest. ",
        f"My case number is {rng.randint(1000000, 9999999)} and nobody has replied in {rng.randint(10, 90)} days. ",
        f"The card ending in {rng.randint(1000, 9999)} was cancelled. ",
        f"I moved to {rng.choice(PLACES)[0]} in {rng.randint(2015, 2024)}. ",
        f"On XX/XX/2025 I called {rng.choice(BANKS)} again. ",
        f"This has gone on for {rng.randint(2, 14)} months and cost me over ${rng.randint(200, 5000)}. ",
    ]))


def make_examples(n: int = 100, seed: int = 7) -> list[Example]:
    """``n`` complaints. Cards and SSNs appear in at least 40% each, so the CI gate has real numbers."""
    rng = random.Random(seed)
    types = list(WRITERS)
    out = []
    for i in range(n):
        e = Example(id=f"SYN-{i:03d}")
        e.add(f"I am writing about my {rng.choice(PRODUCTS)} with {rng.choice(BANKS)}. ")
        picks = rng.sample(types, k=rng.randint(2, 4))
        if i % 5 < 2 and "CARD_NUMBER" not in picks:
            picks.append("CARD_NUMBER")
        if i % 5 in (1, 3) and "SSN" not in picks:
            picks.append("SSN")
        rng.shuffle(picks)
        for k in picks:
            if rng.random() < 0.5:
                _decoy(e, rng)
            WRITERS[k](e, rng)
        _decoy(e, rng)
        e.add("I want this fixed.")
        out.append(e)
    return out
