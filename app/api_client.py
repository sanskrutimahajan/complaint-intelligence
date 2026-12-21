"""Every HTTP call the dashboard makes, in one place.

The dashboard never imports the model or the database: it goes through the same API a bank's
other systems would use, so the demo exercises the production code path.
"""
from __future__ import annotations

import os
from datetime import date

import httpx

DEFAULT_URL = "http://localhost:8000"


class ApiError(Exception):
    """A problem the dashboard should show to the analyst as-is (plain wording, says what to do next)."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class ApiClient:
    def __init__(self, base_url: str | None = None, timeout: float = 5.0, transport: httpx.BaseTransport | None = None):
        self.base_url = (base_url or os.environ.get("API_URL") or DEFAULT_URL).rstrip("/")
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)
        self.timeout = timeout

    # -- transport ------------------------------------------------------------------
    def _request(self, method: str, path: str, **kw):
        try:
            r = self._http.request(method, path, **kw)
        except httpx.TimeoutException as e:
            raise ApiError(f"The routing service at {self.base_url} didn't answer within {self.timeout:.0f} seconds. "
                           "Check that it's running (`make serve`) and try again.") from e
        except httpx.TransportError as e:  # connection refused, DNS, dropped connection
            raise ApiError(f"Can't reach the routing service at {self.base_url}. Start it with `make serve`.") from e
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            if isinstance(detail, list):  # FastAPI validation errors
                detail = "; ".join(f"{'.'.join(map(str, d.get('loc', [])[1:]))}: {d.get('msg')}" for d in detail)
            raise ApiError(str(detail), status=r.status_code)
        return r.json()

    # -- endpoints --------------------------------------------------------------------
    def health(self) -> dict:
        return self._request("GET", "/healthz")

    def queue(self) -> list[dict]:
        return self._request("GET", "/queue")

    def products(self) -> list[str]:
        return self._request("GET", "/products")

    def stats(self) -> dict:
        return self._request("GET", "/stats")

    def model(self) -> dict:
        return self._request("GET", "/model")

    def decision(self, decision_id: int) -> dict:
        return self._request("GET", f"/audit/{decision_id}")

    def audit(self, limit: int = 500) -> list[dict]:
        return self._request("GET", "/audit", params={"limit": limit})

    def route(self, complaint_id: str, text: str, date_received: date | None = None) -> dict:
        body = {"complaint_id": complaint_id, "text": text,
                "date_received": date_received.isoformat() if date_received else None}
        return self._request("POST", "/route", json=body)

    def review(self, decision_id: int, reviewer: str, final_product: str, note: str | None = None) -> dict:
        body = {"reviewer": reviewer, "final_product": final_product, "note": note or None}
        return self._request("POST", f"/review/{decision_id}", json=body)


def get_client() -> ApiClient:
    """The client pages use. Tests replace this function to inject a fake."""
    return ApiClient()
