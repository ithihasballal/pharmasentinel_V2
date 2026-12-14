"""Check a running PharmaSentinel API end to end. Uses only the standard library,
so it runs from any Python, inside or outside the virtual environment.

    python scripts/smoke_test.py                              # http://localhost:8000
    python scripts/smoke_test.py --url http://localhost:8000 --api-key <key>

Exit code 0 = all checks passed, 1 = at least one failed (usable in CI or after a deploy).
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request

FATAL = "Patient on warfarin presented with GI bleeding, went into cardiac arrest and died."


def call(url: str, path: str, body=None, api_key: str | None = None, timeout: float = 180):
    """Return (status, parsed JSON). The long timeout covers the LLM's first call."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    req = urllib.request.Request(url.rstrip("/") + path, headers=headers,
                                 data=json.dumps(body).encode() if body is not None else None)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read() or b"{}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--api-key", default=os.getenv("PVS_API_KEY", ""))
    args = parser.parse_args()
    key = args.api_key or None
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, ok, detail))
        print(f"{'PASS' if ok else 'FAIL'}  {name}{'  - ' + detail if detail else ''}", flush=True)

    status, health = call(args.url, "/health", timeout=10)
    check("health is 200 and model loaded", status == 200 and health.get("model_loaded") is True,
          f"summarizer={health.get('summarizer')}, auth_required={health.get('auth_required')}")

    if health.get("auth_required"):
        status, _ = call(args.url, "/triage", {"case_id": "S0", "text": FATAL})
        check("request without API key is rejected (401)", status == 401, f"got {status}")

    start = time.perf_counter()
    status, r = call(args.url, "/triage", {"case_id": "S1", "text": FATAL}, key)
    took = time.perf_counter() - start
    check("fatal case is P1 with a 7-day deadline",
          status == 200 and r.get("priority") == "P1_urgent" and r.get("reporting_clock_days") == 7,
          f"status={status}, priority={r.get('priority')}, {took:.1f}s")
    summary = (r.get("case_summary") or {})
    check("review case has a summary", bool(summary.get("summary")),
          f"generated_by={summary.get('generated_by')}")

    status, batch = call(args.url, "/triage/batch", [
        {"case_id": "A", "text": "Question about the price of lisinopril."},
        {"case_id": "B", "text": "Got really dizzy and fell after taking warfarin."},
        {"case_id": "C", "text": "Collapsed with anaphylactic shock after amoxicillin and died."},
    ], key)
    order = [c.get("case_id") for c in batch] if status == 200 else []
    check("batch is returned as a work queue (C, B, A)", order == ["C", "B", "A"], f"order={order}")

    status, _ = call(args.url, "/triage", {"case_id": "S2", "text": ""}, key)
    check("empty text is rejected (422)", status == 422, f"got {status}")

    failed = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - failed}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
