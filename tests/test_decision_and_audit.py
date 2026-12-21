from datetime import date

import pytest

from complaint_intel.service.audit import AuditLog
from complaint_intel.service.decision import decide


def test_confident_unflagged_is_auto_routed():
    d = decide("Mortgage", 0.9, [], date(2026, 1, 1), min_confidence=0.6)
    assert d.action == "auto_route" and d.due_date == "2026-01-16"


@pytest.mark.parametrize("conf,flags", [(0.4, []), (0.95, ["older_american"])])
def test_low_confidence_or_risk_goes_to_review(conf, flags):
    assert decide("Mortgage", conf, flags, min_confidence=0.6).action == "human_review"


def test_audit_queue_orders_risk_first_and_review_closes(tmp_path):
    log = AuditLog(tmp_path / "a.sqlite")
    a = log.record("C1", "m", decide("Mortgage", 0.4, [], date(2026, 1, 1)))
    b = log.record("C2", "m", decide("Mortgage", 0.9, ["servicemember"], date(2026, 2, 1)))
    log.record("C3", "m", decide("Mortgage", 0.9, [], date(2026, 1, 1)))
    assert [r["id"] for r in log.queue()] == [b, a]
    reviewed = log.review(a, "analyst1", "Credit card", "wrong product")
    assert reviewed["status"] == "reviewed" and reviewed["reviews"][0]["final_product"] == "Credit card"
    with pytest.raises(ValueError):
        log.review(a, "analyst1", "Credit card")


@pytest.mark.parametrize("flag", ["older_american", "servicemember"])
def test_single_flag_sends_confident_complaint_to_review(flag):
    d = decide("Mortgage", 0.99, [flag], date(2026, 1, 1), min_confidence=0.6)
    assert d.action == "human_review"
    assert d.reasons == [f"risk flags: {flag}"]  # the flag is the only reason recorded
