"""Prompting tests. Every backend is mocked: CI never calls Ollama or Gemini and needs no API key."""
import io
import json
import urllib.error

import numpy as np
import pandas as pd
import pytest

from complaint_intel.models.prompting import (
    UNPARSEABLE,
    Completion,
    PromptRouter,
    QuotaExhausted,
    RateLimited,
    assert_no_overlap,
    build_fixed_inputs,
    build_user_prompt,
    output_schema,
    parse_answer,
)

LABELS = ["Credit card", "Debt collection", "Mortgage"]


class FakeBackend:
    """Returns scripted replies in order; a RateLimited instance in the script is raised instead."""

    name, model = "fake", "fake-model"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def complete(self, system, user, schema):
        self.calls.append(user)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return Completion(text=r, input_tokens=100, output_tokens=10)


def router(replies, tmp_path, **kw):
    sleeps = []
    r = PromptRouter(backend=FakeBackend(replies), cache_dir=tmp_path, sleep=sleeps.append, **kw)
    r.fit(LABELS, LABELS)
    return r, sleeps


def ok(product, conf=0.9):
    return json.dumps({"product": product, "confidence": conf})


# -- parsing --------------------------------------------------------------------

def test_parse_valid_json():
    assert parse_answer(ok("Mortgage", 0.8), LABELS) == ("Mortgage", 0.8)


def test_parse_json_wrapped_in_text():
    assert parse_answer('Sure! {"product": "Credit card", "confidence": 0.7} hope that helps', LABELS) == ("Credit card", 0.7)


@pytest.mark.parametrize("raw", ["not json", ok("Car loan"), '{"confidence": 0.9}', "[]", ""])
def test_parse_rejects_invalid(raw):
    assert parse_answer(raw, LABELS) is None


def test_parse_clamps_confidence():
    assert parse_answer(ok("Mortgage", 7), LABELS) == ("Mortgage", 1.0)


def test_schema_restricts_product_to_labels():
    assert output_schema(LABELS)["properties"]["product"]["enum"] == LABELS


# -- retry and unparseable --------------------------------------------------------

def test_invalid_label_is_retried_once(tmp_path):
    r, _ = router([ok("Car loan"), ok("Mortgage")], tmp_path)
    rec = r.route_one("1", "my escrow account")
    assert rec["product"] == "Mortgage" and rec["attempts"] == 2 and rec["input_tokens"] == 200


def test_two_invalid_answers_count_as_unparseable(tmp_path):
    r, _ = router(["garbage", ok("Car loan")], tmp_path)
    rec = r.route_one("1", "text")
    assert rec["status"] == "unparseable" and rec["product"] == UNPARSEABLE
    assert len(r.backend.calls) == 2  # exactly one retry


# -- rate limits --------------------------------------------------------------------

def test_429_backs_off_then_succeeds(tmp_path):
    r, sleeps = router([RateLimited(None), RateLimited(12.0), ok("Credit card")], tmp_path, base_backoff_s=5)
    rec = r.route_one("1", "card charged twice")
    assert rec["product"] == "Credit card"
    assert sleeps == [5.0, 12.0]  # exponential default, then the server's Retry-After


def test_persistent_429_raises_quota_exhausted(tmp_path):
    r, sleeps = router([RateLimited(None)] * 4, tmp_path, max_rate_retries=3, base_backoff_s=1)
    with pytest.raises(QuotaExhausted):
        r.route_one("1", "text")
    assert sleeps == [1, 2, 4]


# -- cache and resume -------------------------------------------------------------------

def test_cache_resumes_without_resending(tmp_path):
    r, _ = router([ok("Mortgage"), RateLimited(None)], tmp_path, max_rate_retries=0)
    with pytest.raises(QuotaExhausted):
        r.predict_records(["a", "b"], ["escrow", "card"])  # 'a' done, then the quota runs out on 'b'
    r2, _ = router([ok("Credit card")], tmp_path)
    recs = r2.predict_records(["a", "b"], ["escrow", "card"])
    assert [x["product"] for x in recs] == ["Mortgage", "Credit card"]
    assert len(r2.backend.calls) == 1  # 'a' came from the cache


def test_cache_is_separate_per_mode(tmp_path):
    zero, _ = router([], tmp_path)
    few, _ = router([], tmp_path, few_shot=True)
    assert zero.cache_path != few.cache_path


# -- prompts and fixed inputs ----------------------------------------------------------

def test_zero_shot_prompt_has_no_examples_and_few_shot_does():
    ex = [{"complaint_id": "9", "product": "Mortgage", "text": "escrow shortage"}]
    assert "Examples:" not in build_user_prompt("text", LABELS, None)
    assert "escrow shortage" in build_user_prompt("text", LABELS, ex)


def _splits():
    rng = np.random.default_rng(0)
    def frame(start, n):
        return pd.DataFrame({
            "complaint_id": [str(start + i) for i in range(n)],
            "product": [LABELS[i % 3] for i in range(n)],
            "text": [f"complaint {start + i} " + "word " * int(rng.integers(50, 100)) for i in range(n)],
        })
    return frame(0, 60), frame(1000, 50)


def test_few_shot_examples_come_from_train_and_never_from_test_sample(tmp_path):
    from complaint_intel.config import PromptingConfig

    train, test = _splits()
    sample, examples = build_fixed_inputs(train, test, PromptingConfig(sample_size=30), out_dir=tmp_path)
    ex_ids = {e["complaint_id"] for e in examples}
    assert ex_ids <= set(train["complaint_id"])
    assert not ex_ids & set(sample["complaint_id"])
    assert {e["product"] for e in examples} == set(LABELS)  # one per product


def test_fixed_inputs_are_reused_across_runs(tmp_path):
    from complaint_intel.config import PromptingConfig

    train, test = _splits()
    s1, e1 = build_fixed_inputs(train, test, PromptingConfig(sample_size=30), out_dir=tmp_path)
    s2, e2 = build_fixed_inputs(train.sample(frac=1, random_state=1), test, PromptingConfig(sample_size=30), out_dir=tmp_path)
    assert s1["complaint_id"].tolist() == s2["complaint_id"].tolist() and e1 == e2


def test_overlap_check_raises():
    sample = pd.DataFrame({"complaint_id": ["5"], "text": ["x"]})
    with pytest.raises(ValueError):
        assert_no_overlap([{"complaint_id": "5", "text": "y", "product": "Mortgage"}], sample)


def test_predict_proba_follows_shared_interface(tmp_path):
    r, _ = router([ok("Mortgage", 0.8), "junk", "junk"], tmp_path)
    proba = r.predict_proba(["escrow problem", "unclear"])
    assert proba.shape == (2, 3) and np.allclose(proba.sum(axis=1), 1)
    assert proba[0].argmax() == LABELS.index("Mortgage")
    assert np.allclose(proba[1], 1 / 3)  # unparseable: no product preferred


# -- Gemini backend (HTTP mocked) -------------------------------------------------------

class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_gemini_requires_api_key(monkeypatch):
    from complaint_intel.models.prompting_gemini import GeminiBackend

    from complaint_intel.models import prompting_gemini as g

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(g, "_key_from_dotenv", lambda: "")  # ignore a developer's local .env
    with pytest.raises(RuntimeError):
        GeminiBackend()


def test_gemini_request_and_response(monkeypatch):
    from complaint_intel.models import prompting_gemini as g

    seen = {}

    def fake_urlopen(req, timeout):
        seen["url"], seen["headers"], seen["body"] = req.full_url, dict(req.header_items()), json.loads(req.data)
        payload = {"candidates": [{"content": {"parts": [{"text": ok("Mortgage")}]}}],
                   "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 9, "thoughtsTokenCount": 3}}
        return FakeResponse(json.dumps(payload).encode())

    monkeypatch.setattr(g.urllib.request, "urlopen", fake_urlopen)
    backend = g.GeminiBackend(api_key="test-key")
    out = backend.complete("sys", "user", output_schema(LABELS))
    assert seen["url"].endswith(f"/models/{backend.model}:generateContent")
    assert seen["headers"]["X-goog-api-key"] == "test-key"
    gc = seen["body"]["generationConfig"]
    assert gc["temperature"] == 0 and gc["responseJsonSchema"]["properties"]["product"]["enum"] == LABELS
    assert out.text == ok("Mortgage") and out.input_tokens == 120 and out.output_tokens == 12  # thinking counted


def test_gemini_429_reads_retry_delay(monkeypatch):
    from complaint_intel.models import prompting_gemini as g

    body = json.dumps({"error": {"code": 429, "details": [{"retryDelay": "17s"}]}}).encode()

    def fake_urlopen(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, io.BytesIO(body))

    monkeypatch.setattr(g.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RateLimited) as e:
        g.GeminiBackend(api_key="k").complete("s", "u", output_schema(LABELS))
    assert e.value.retry_after == 17.0


def test_prompt_metrics_estimates_paid_cost():
    from complaint_intel.eval.run_prompting import prompt_metrics

    recs = [{"product": "Mortgage", "status": "ok", "attempts": 1, "latency_ms": 100.0,
             "input_tokens": 1000, "output_tokens": 100},
            {"product": UNPARSEABLE, "status": "unparseable", "attempts": 2, "latency_ms": 300.0,
             "input_tokens": 2000, "output_tokens": 200}]
    m = prompt_metrics(["Mortgage", "Credit card"], recs, LABELS, price_in=0.30, price_out=2.50)
    assert m["unparseable_rate"] == 0.5 and m["cost_per_1k_usd"] == 0.0
    # per complaint: 1500 in, 150 out -> (1500*0.30 + 150*2.50)/1e6 = $0.000825 -> $0.825 per 1,000
    assert m["estimated_paid_cost_per_1k_usd"] == pytest.approx(0.825)


def test_daily_quota_stops_without_backoff(tmp_path):
    r, sleeps = router([RateLimited(30.0, daily=True)], tmp_path)
    with pytest.raises(QuotaExhausted):
        r.route_one("1", "text")
    assert sleeps == []  # no point waiting minutes for a per-day quota


def test_gemini_daily_quota_429_is_detected(monkeypatch):
    from complaint_intel.models import prompting_gemini as g

    body = json.dumps({"error": {"code": 429, "details": [
        {"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
        {"retryDelay": "3600s"}]}}).encode()

    def fake_urlopen(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, io.BytesIO(body))

    monkeypatch.setattr(g.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RateLimited) as e:
        g.GeminiBackend(api_key="k").complete("s", "u", output_schema(LABELS))
    assert e.value.daily and e.value.retry_after == 3600.0


@pytest.mark.parametrize("code", [500, 503])
def test_gemini_server_errors_are_retryable(monkeypatch, code):
    from complaint_intel.models import prompting_gemini as g

    def fake_urlopen(req, timeout):
        raise urllib.error.HTTPError(req.full_url, code, "Unavailable", {}, io.BytesIO(b'{"error":{"status":"UNAVAILABLE"}}'))

    monkeypatch.setattr(g.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RateLimited) as e:
        g.GeminiBackend(api_key="k").complete("s", "u", output_schema(LABELS))
    assert not e.value.daily


def test_gemini_bad_request_is_not_retried(monkeypatch):
    from complaint_intel.models import prompting_gemini as g

    def fake_urlopen(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(b"bad schema"))

    monkeypatch.setattr(g.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError):
        g.GeminiBackend(api_key="k").complete("s", "u", output_schema(LABELS))


def test_pacing_wait_is_not_counted_as_latency(tmp_path):
    """Free-tier pacing happens before the timer starts, so latency is the request alone."""
    import time

    class PacedBackend:
        name, model = "fake", "m"

        def pace(self):
            time.sleep(0.3)

        def complete(self, system, user, schema):
            return Completion(text=ok("Mortgage"), input_tokens=10, output_tokens=5)

    r = PromptRouter(backend=PacedBackend(), cache_dir=tmp_path).fit(LABELS, LABELS)
    rec = r.route_one("1", "my mortgage servicer lost my payment")
    assert rec["timing"] == "call_only" and rec["latency_ms"] < 100


def test_gemini_latency_ignores_records_timed_with_pacing():
    from complaint_intel.eval.run_prompting import prompt_metrics

    old = {"product": "Mortgage", "status": "ok", "attempts": 1, "latency_ms": 4300.0, "input_tokens": 1, "output_tokens": 1}
    new = {**old, "latency_ms": 500.0, "timing": "call_only"}
    m = prompt_metrics(["Mortgage", "Mortgage"], [old, new], LABELS, call_only_latency=True, measured_on="Google API")
    assert m["latency"]["p95_ms"] == 500.0 and m["latency"]["n_timed"] == 1
    assert m["n"] == 2  # quality still uses every answer
    m = prompt_metrics(["Mortgage"], [old], LABELS, call_only_latency=True)
    assert m["latency"]["p95_ms"] is None


@pytest.mark.parametrize("exc", ["remote", "reset"])
def test_gemini_dropped_connection_is_retried(monkeypatch, exc):
    import http.client

    from complaint_intel.models import prompting_gemini as g

    err = http.client.RemoteDisconnected("closed") if exc == "remote" else ConnectionResetError("reset")

    def fake_urlopen(req, timeout):
        raise err

    monkeypatch.setattr(g.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RateLimited) as e:
        g.GeminiBackend(api_key="k").complete("s", "u", output_schema(LABELS))
    assert not e.value.daily  # temporary: the router backs off and retries


# -- request accounting (a day's quota counts requests, not answers) -------------------


def test_every_retry_is_counted_as_a_request(tmp_path):
    """One answer that needed a 429 retry, a 5xx retry, a dropped connection and an invalid-answer retry."""
    replies = [RateLimited(None), RateLimited(None, kind="server"), RateLimited(None, kind="network"),
               '{"product": "Not a product", "confidence": 0.5}', ok("Mortgage"), ok("Credit card")]
    r, _ = router(replies, tmp_path)
    r.predict_records(["1", "2"], ["a", "b"])
    c = r.requests
    assert (c.sent, c.answered, c.answers_saved) == (6, 3, 2)
    assert (c.rate_limited, c.server_errors, c.network_errors, c.invalid_answers) == (1, 1, 1, 1)
    assert c.sent == r.backend.calls.__len__()  # the count matches what the backend actually received
    assert "Requests sent: 6 for 2 answers saved (4 extra)" in c.summary()


def test_cached_answers_send_no_requests(tmp_path):
    r, _ = router([ok("Mortgage")], tmp_path)
    r.predict_records(["1"], ["a"])
    again, _ = router([], tmp_path)
    again.predict_records(["1"], ["a"])
    assert again.requests.sent == 0 and again.requests.answers_saved == 0


def test_daily_quota_and_other_errors_are_counted(tmp_path):
    r, _ = router([ok("Mortgage"), RateLimited(30.0, daily=True)], tmp_path)
    with pytest.raises(QuotaExhausted):
        r.predict_records(["1", "2"], ["a", "b"])
    assert (r.requests.sent, r.requests.daily_quota, r.requests.answers_saved) == (2, 1, 1)

    r2, _ = router([RuntimeError("Gemini HTTP 400")], tmp_path / "other")
    with pytest.raises(RuntimeError):
        r2.predict_records(["1"], ["a"])
    assert (r2.requests.sent, r2.requests.other_errors) == (1, 1)


def test_one_count_is_shared_across_modes(tmp_path):
    from complaint_intel.models.prompting import RequestCount

    shared = RequestCount()
    zero, _ = router([ok("Mortgage")], tmp_path, requests=shared)
    few, _ = router([ok("Mortgage")], tmp_path, few_shot=True, requests=shared)
    zero.predict_records(["1"], ["a"])
    few.predict_records(["1"], ["a"])
    assert shared.sent == 2 and shared.answers_saved == 2


def test_run_log_records_requests_next_to_answers_and_the_pacific_quota_day(tmp_path):
    from datetime import datetime, timezone

    from complaint_intel.eval.run_prompting import log_run
    from complaint_intel.models.prompting import RequestCount

    count = RequestCount(sent=290, answered=280, rate_limited=6, daily_quota=1, answers_saved=275)
    # 08:30 UTC on 21 Dec is 00:30 Pacific: already the new quota day (14:00 IST)
    rec = log_run("gemini", "gemini-3.5-flash-lite", ["few"], count, "daily_quota", {"few": 275},
                  now=datetime(2026, 12, 21, 8, 30, tzinfo=timezone.utc), log_dir=tmp_path)
    assert rec["quota_day"] == "2026-12-21"
    log_run("gemini", "gemini-3.5-flash-lite", ["few"], RequestCount(), "complete", {"few": 275},
            now=datetime(2026, 12, 21, 7, 59, tzinfo=timezone.utc), log_dir=tmp_path)  # 23:59 Pacific, day before
    lines = [json.loads(x) for x in (tmp_path / "gemini_runs.jsonl").read_text().splitlines()]
    assert [x["quota_day"] for x in lines] == ["2026-12-21", "2026-12-20"]
    assert lines[0]["requests"]["sent"] == 290 and lines[0]["requests"]["answers_saved"] == 275
    assert lines[0]["outcome"] == "daily_quota"


def test_gemini_errors_are_classified(monkeypatch):
    import http.client

    from complaint_intel.models import prompting_gemini as g

    backend = g.GeminiBackend(api_key="test-key")
    for exc, kind in [(urllib.error.HTTPError("u", 503, "busy", {}, io.BytesIO(b"")), "server"),
                      (http.client.RemoteDisconnected("gone"), "network")]:
        def boom(*a, exc=exc, **k):
            raise exc
        monkeypatch.setattr(g.urllib.request, "urlopen", boom)
        with pytest.raises(RateLimited) as e:
            backend.complete("s", "u", {})
        assert e.value.kind == kind


def test_usage_sums_requests_per_quota_day(tmp_path):
    from datetime import datetime, timezone

    from complaint_intel.eval.run_prompting import log_run, usage_by_day
    from complaint_intel.models.prompting import RequestCount

    day = datetime(2026, 12, 22, 9, 0, tzinfo=timezone.utc)
    log_run("gemini", "m", ["few"], RequestCount(sent=120, answers_saved=118), "interrupted", {}, now=day, log_dir=tmp_path)
    log_run("gemini", "m", ["few"], RequestCount(sent=385, answers_saved=380, daily_quota=1), "daily_quota", {},
            now=day, log_dir=tmp_path)
    assert usage_by_day("gemini", tmp_path) == {
        "2026-12-22": {"runs": 2, "sent": 505, "answers_saved": 498, "daily_quota_hit": True}}
