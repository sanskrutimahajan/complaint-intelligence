"""Generate a small SYNTHETIC sample in the CFPB CSV format.

Used only for tests and a pipeline smoke run. It is not real complaint data and
its metrics mean nothing; real results come from the CFPB download.
"""
from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

random.seed(7)
OUT = Path(__file__).resolve().parents[1] / "data" / "sample" / "complaints_sample.csv"

PRODUCTS = {
    "Credit card": ["my credit card was charged twice", "the card issuer raised my interest rate",
                    "a late fee appeared on my card statement", "my credit limit was cut without notice"],
    "Mortgage": ["my mortgage servicer misapplied my escrow payment", "the loan modification was denied",
                 "they started foreclosure while my application was pending", "my monthly mortgage payment increased"],
    "Debt collection": ["a debt collector keeps calling about a debt I do not owe", "the collector threatened legal action",
                        "they refused to validate the debt", "collection calls at work after I asked them to stop"],
    "Checking or savings account": ["the bank froze my checking account", "an overdraft fee was charged twice",
                                    "a deposit was never credited to my savings account", "they closed my account without notice"],
    "Credit reporting": ["my credit report shows an account that is not mine", "the bureau did not fix the error after my dispute",
                         "a paid account is still reported as late", "my report has wrong personal information"],
}
FILLER = ["I contacted them XXXX times.", "Nobody helped me.", "This happened on XX/XX/XXXX.", "I want this fixed.",
          "I spoke to a representative.", "I sent documents twice.", "This is causing me stress."]
OLDER = ["I am a retired senior on a fixed income.", "I am 78 years old.", "As an elderly customer"]
MILITARY = ["I am an active duty servicemember.", "I am a veteran deployed overseas.", "As a military family"]


def make(n: int = 1500) -> pd.DataFrame:
    rows, start = [], date(2023, 1, 1)
    for i in range(n):
        product = random.choice(list(PRODUCTS))
        parts = [random.choice(PRODUCTS[product])] + random.sample(FILLER, 3)
        tags = []
        if random.random() < 0.08:
            parts.insert(0, random.choice(OLDER)); tags.append("Older American")
        if random.random() < 0.05:
            parts.insert(0, random.choice(MILITARY)); tags.append("Servicemember")
        rows.append({
            "Date received": (start + timedelta(days=int(i * 1000 / n))).isoformat(),
            "Product": product,
            "Issue": "Synthetic issue",
            "Consumer complaint narrative": " ".join(parts),
            "Company": random.choice(["Bank A", "Bank B", "Servicer C"]),
            "State": random.choice(["MA", "NY", "CA", "TX"]),
            "Tags": ", ".join(tags) if tags else None,
            "Complaint ID": str(100000 + i),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    make().to_csv(OUT, index=False)
    print(f"Wrote {OUT}")
