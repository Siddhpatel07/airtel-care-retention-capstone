"""Part E3: input guard rails and a rate limiter.  Usage: python guards.py"""
import os
from collections import deque

import pandas as pd

BLOCKED = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
MAX_CHARS = 300
MAX_REPEAT = 8


def has_repeated_chars(text, limit=MAX_REPEAT):
    run = 0
    previous = None
    for ch in text:
        run = run + 1 if ch == previous else 1
        previous = ch
        if run >= limit:
            return True
    return False


def guard(text):
    """First matching decision, in this order: empty, too_long, blocked_keyword, repeated_chars, allow."""
    if not isinstance(text, str) or text.strip() == "":
        return "empty"
    if len(text) > MAX_CHARS:
        return "too_long"
    low = text.lower()
    if any(phrase in low for phrase in BLOCKED):
        return "blocked_keyword"
    if has_repeated_chars(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Allows a call at time t when fewer than max_calls allowed calls lie in (t - window, t]."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window = window_seconds
        self.allowed = deque()

    def allow(self, timestamp):
        while self.allowed and self.allowed[0] <= timestamp - self.window:
            self.allowed.popleft()
        if len(self.allowed) < self.max_calls:
            self.allowed.append(timestamp)
            return True
        return False  # a denied call is not counted


def main():
    os.makedirs("outputs", exist_ok=True)
    tests = pd.read_csv("data/guard_tests.csv", keep_default_na=False)
    rows = []
    for t in tests.itertuples():
        got = guard(t.text)
        rows.append((t.test_id, t.expected, got, got == t.expected))
    results = pd.DataFrame(rows, columns=["test_id", "expected", "got", "pass"])
    results.to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    stamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rate = pd.DataFrame([(i, ts, limiter.allow(ts)) for i, ts in enumerate(stamps)],
                        columns=["index", "timestamp", "allowed"])
    rate.to_csv("outputs/rate_limit_results.csv", index=False)

    print(results.to_string(index=False))
    print(rate.to_string(index=False))


if __name__ == "__main__":
    main()