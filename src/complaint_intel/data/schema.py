"""Source column names and the internal names used across the project.

The official CFPB CSV uses title-case names; the Hugging Face mirror uses snake_case.
Both map to the same internal names.
"""

CFPB_COLUMNS = {
    "Complaint ID": "complaint_id",
    "Date received": "date_received",
    "Product": "product",
    "Sub-product": "sub_product",
    "Issue": "issue",
    "Consumer complaint narrative": "text",
    "Company": "company",
    "State": "state",
    "Tags": "tags",
    "Submitted via": "channel",
}

MIRROR_COLUMNS = {
    "complaint_id": "complaint_id",
    "date_received": "date_received",
    "product": "product",
    "sub_product": "sub_product",
    "issue": "issue",
    "consumer_complaint_narrative": "text",
    "company": "company",
    "state": "state",
    "tags": "tags",
}

REQUIRED = ["complaint_id", "date_received", "product", "text"]

# CFPB "Submitted via" values. The mirror has no such column; prepare.py joins it from the official
# CSV by complaint ID. Complaints it can't match are "Unknown".
CHANNELS = ["Web", "Phone", "Email", "Postal mail", "Referral", "Fax"]
UNKNOWN_CHANNEL = "Unknown"

# CFPB renamed several products on 2023-08-25. Old (product, sub-product) -> current product,
# so one label set covers the whole window (ADR 002). None matches any sub-product.
_CREDIT_REPORTING_OLD = "Credit reporting, credit repair services, or other personal consumer reports"
_CARD_OLD = "Credit card or prepaid card"
PRODUCT_RENAMES: dict[tuple[str, str | None], str] = {
    (_CREDIT_REPORTING_OLD, "Credit repair services"): "Debt or credit management",
    (_CREDIT_REPORTING_OLD, None): "Credit reporting or other personal consumer reports",
    (_CARD_OLD, "General-purpose credit card or charge card"): "Credit card",
    (_CARD_OLD, "Store credit card"): "Credit card",
    (_CARD_OLD, None): "Prepaid card",  # every other sub-product is a prepaid card type
    ("Payday loan, title loan, or personal loan", None): "Payday loan, title loan, personal loan, or advance loan",
}


def current_product(product: str, sub_product: str | None) -> str:
    """Map a product name to its current (post-2023-08-25) CFPB name; current names pass through."""
    return PRODUCT_RENAMES.get((product, sub_product)) or PRODUCT_RENAMES.get((product, None)) or product
