"""Part B, Tasks 1 and 2: build data/care.db from Part A's clean files and prove the constraints work.

Run from the repository root, after part_a_clean.py:
    python build_db.py
Writes: data/care.db (binary, not committed), outputs/db_counts.csv, outputs/constraint_tests.csv.
"""
import csv
import os
import sqlite3

import pandas as pd

DB_PATH = "data/care.db"
TABLES = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]


def connect(path=DB_PATH):
    """Open a connection. Foreign keys are OFF by default in SQLite, so every connection turns them on."""
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def rows_of(df):
    """DataFrame -> list of plain Python tuples, with missing values as None (SQL NULL)."""
    return list(df.astype(object).where(df.notna(), None).itertuples(index=False, name=None))


def load(conn):
    """Create the tables from schema.sql, then load the clean files parents-first."""
    with open("schema.sql", encoding="utf-8") as f:
        conn.executescript(f.read())

    plans = pd.read_csv("data/plans.csv")
    conn.executemany("INSERT INTO plans VALUES (?, ?, ?, ?, ?)", rows_of(plans))

    agents = pd.read_csv("data/agents.csv")
    conn.executemany("INSERT INTO agents VALUES (?, ?, ?, ?, ?)", rows_of(agents))

    subs = pd.read_csv("data/clean/subscribers.csv", keep_default_na=False, dtype={"phone": str})
    subs["autopay"] = subs["autopay"].map({"Yes": 1, "No": 0})              # stored as 1 / 0
    subs["signup_date"] = subs["signup_date"].replace("", None)             # unreadable dates stay NULL
    subs["cancellation_reason"] = subs["cancellation_reason"].replace("", None)   # did not cancel = NULL
    cols = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months", "monthly_charges_inr",
            "support_calls_30d", "autopay", "signup_date", "cancellation_reason", "retention_offer_declined", "churned"]
    # bookkeeping columns (*_imputed, billing_mismatch, signup_date_invalid) stay out of the database
    conn.executemany("INSERT INTO subscribers (%s) VALUES (%s)" % (", ".join(cols), ", ".join("?" * len(cols))),
                     rows_of(subs[cols]))

    tickets = pd.read_csv("data/clean/tickets.csv")                          # empty resolution_hours -> NaN -> NULL
    conn.executemany("INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows_of(tickets))

    usage = pd.read_csv("data/clean/monthly_usage.csv")
    conn.executemany("INSERT INTO monthly_usage VALUES (?, ?, ?)", rows_of(usage))
    conn.commit()


def table_counts(conn):
    return [(t, conn.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]) for t in TABLES]


# one valid subscriber row to start from; every test breaks exactly one thing in it
GOOD = {"subscriber_id": "S9001", "name": "Test Person", "phone": "9000000001", "city": "Delhi", "plan_id": "P01",
        "contract": "month-to-month", "tenure_months": 12, "monthly_charges_inr": 299.0, "support_calls_30d": 0,
        "autopay": 1, "signup_date": "2025-10-31", "cancellation_reason": None,
        "retention_offer_declined": 0, "churned": 0}


def insert_subscriber(conn, **changes):
    row = dict(GOOD, **changes)
    conn.execute("INSERT INTO subscribers (%s) VALUES (%s)" % (", ".join(row), ", ".join("?" * len(row))),
                 list(row.values()))


def constraint_tests(conn):
    """Try five bad inserts, catch the error, roll back. Returns rows (test, raised, message)."""
    existing_phone = conn.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]
    attempts = [
        ("fk_unknown_plan", lambda: insert_subscriber(conn, plan_id="P99")),
        ("pk_duplicate", lambda: insert_subscriber(conn, subscriber_id="S0001")),
        ("unique_phone", lambda: insert_subscriber(conn, phone=existing_phone)),
        ("not_null_name", lambda: insert_subscriber(conn, name=None)),
        ("fk_unknown_subscriber", lambda: conn.execute(
            "INSERT INTO tickets VALUES ('T9999', 'S9999', '2026-10-01T10:00:00', 'billing', 'app', 'Low', "
            "'Delhi', 'A01', 1.0, 'test ticket')")),
    ]
    results = []
    for name, attempt in attempts:
        try:
            attempt()
            results.append((name, False, "no error: the constraint did not work"))
        except sqlite3.IntegrityError as error:
            results.append((name, True, str(error)))
        conn.rollback()                                      # every test insert is undone

    # defaults: leave out country and support_calls_30d and read back what the database filled in
    cols = [c for c in GOOD if c != "support_calls_30d"]
    conn.execute("INSERT INTO subscribers (%s) VALUES (%s)" % (", ".join(cols), ", ".join("?" * len(cols))),
                 [GOOD[c] for c in cols])
    country, calls = conn.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = ?", (GOOD["subscriber_id"],)).fetchone()
    results.append(("defaults", False, "country=%s;support_calls_30d=%s" % (country, calls)))
    conn.rollback()
    return results


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)                                   # always rebuild from scratch: repeatable
    conn = connect()
    load(conn)
    counts_before = table_counts(conn)
    write_csv("outputs/db_counts.csv", ["table", "rows"], counts_before)
    tests = constraint_tests(conn)
    write_csv("outputs/constraint_tests.csv", ["test", "raised", "message"],
              [(t, str(r).lower(), m) for t, r, m in tests])
    assert table_counts(conn) == counts_before, "a test insert was not rolled back"
    conn.close()
    print("care.db built:", dict(table_counts(connect())))


if __name__ == "__main__":
    main()