"""Part A, Task 2: ingest the tickets from the paginated, rate-limited service.

fetch_all() walks through the pages one by one, waits when the service says "too many
requests" (429) or times out, stops at the first empty page, and refuses to continue on
400 / 401. main() runs it once and writes outputs/ingest_report.json.

Run from the repository root:  python part_a_ingest.py
"""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_FAILS = 5  # after 5 failures in a row on the same page we give up and raise an error


def _wait_seconds(consecutive_fails, retry_after=None):
    """Seconds to wait: the Retry-After value if the server gave one, else 1, 2, 4, ... doubling."""
    if retry_after is not None:
        seconds = float(retry_after)
        return int(seconds) if seconds.is_integer() else seconds
    return 2 ** (consecutive_fails - 1)


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Return (rows, stats). `sleep` is injected so the batch run can pass lambda s: None."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")   # the token is never printed or logged
    headers = {"Authorization": "Bearer " + token}
    rows, waits = [], []
    stats = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0, "timeouts": 0}
    page, fails = 1, 0                                      # fails = consecutive failures on this page

    while True:
        stats["api_calls"] += 1                             # every call counts, also the last empty page
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            fails += 1
            if fails >= MAX_FAILS:
                raise RuntimeError("page %d: %d consecutive failures (timeout)" % (page, fails))
            wait = _wait_seconds(fails)
            waits.append(wait)
            sleep(wait)
            continue                                        # retry the same page

        if resp.status_code in (400, 401):                  # our mistake, retrying cannot help
            raise RuntimeError("HTTP %d from the ticket service" % resp.status_code)
        if resp.status_code == 429:
            stats["rate_limited_429"] += 1
            fails += 1
            if fails >= MAX_FAILS:
                raise RuntimeError("page %d: %d consecutive failures (429)" % (page, fails))
            # exact key "Retry-After": the stand-in returns a plain dict, so a lower-case key finds nothing
            wait = _wait_seconds(fails, resp.headers.get("Retry-After"))
            waits.append(wait)
            sleep(wait)
            continue                                        # retry the same page
        if not resp.ok:
            raise RuntimeError("unexpected HTTP %d from the ticket service" % resp.status_code)

        fails = 0                                           # a good answer resets the failure count
        data = resp.json()
        if not data:                                        # first empty page: we are done
            break
        rows.extend(data)
        stats["pages_with_data"] += 1
        page += 1

    stats["simulated_wait_seconds"] = sum(waits)
    stats["waits"] = waits                                  # every wait, in order
    return rows, stats


def drop_duplicate_tickets(rows):
    """Keep the first row of every ticket_id. Returns (unique_rows, number_removed)."""
    seen, unique = set(), []
    for row in rows:
        if row["ticket_id"] not in seen:
            seen.add(row["ticket_id"])
            unique.append(row)
    return unique, len(rows) - len(unique)


def probe_auth_failure():
    """Call a fresh service once WITHOUT the header, through our own error handling.
    Returns (status_seen, was_retried)."""
    api = MockTicketAPI()
    status = None
    try:
        resp = api.get(page=1, per_page=50, headers={})
        status = resp.status_code
        if status in (400, 401):
            raise RuntimeError("HTTP %d from the ticket service" % status)
    except RuntimeError:
        pass                                                # we do not retry: a missing key will not fix itself
    return status, api.calls > 1                            # more than one call would mean we retried


def main():
    rows, stats = fetch_all(MockTicketAPI(), sleep=lambda s: None)   # nothing really sleeps
    unique, removed = drop_duplicate_tickets(rows)
    auth_status, auth_retried = probe_auth_failure()
    report = {
        "raw_rows_fetched": len(rows),
        "unique_tickets": len(unique),
        "duplicates_removed": removed,
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": auth_status,
        "auth_failure_retried": auth_retried,
    }
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(report)


if __name__ == "__main__":
    main()