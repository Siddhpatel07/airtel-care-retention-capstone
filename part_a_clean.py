"""Part A: audit, validate and clean the raw data. Writes the three clean files and the reports.

Run from the repository root, after generate_data.py and part_a_ingest.py:
    python part_a_clean.py

Order of work: (1) audit the raw subscribers, (2) validate the raw records, (3) clean the
subscribers (run twice to prove the result is repeatable), (4) clean tickets and usage,
(5) validate the clean records, (6) measure the cost of the imputation choice.
"""
import hashlib
import json
import os
import random

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import drop_duplicate_tickets, fetch_all
from schema_check import MISSING_TOKENS, validate_all

RAW_PATH = "data/raw_subscribers.csv"
PLANS_PATH = "data/plans.csv"
CLEAN_SUBS = "data/clean/subscribers.csv"
CLEAN_TICKETS = "data/clean/tickets.csv"
CLEAN_USAGE = "data/clean/monthly_usage.csv"

FINAL_COLUMNS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
                 "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
                 "retention_offer_declined", "churned", "tenure_months_imputed", "monthly_charges_inr_imputed",
                 "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"]
TICKET_COLUMNS = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority", "city",
                  "agent_id", "resolution_hours", "text"]


def read_raw():
    """Read everything as text so placeholders such as NA and null stay visible."""
    return pd.read_csv(RAW_PATH, dtype=str, keep_default_na=False)


def is_missing_text(series):
    """True where a text value is empty after trimming, or one of NA / null / None."""
    return series.str.strip().isin(MISSING_TOKENS)


# --------------------------------------------------------------------------------------
# 1. Audit: count what is wrong in the raw export (nothing is changed here)
# --------------------------------------------------------------------------------------
def audit_subscribers(raw, plans):
    no_exact = raw.drop_duplicates()
    tenure = pd.to_numeric(raw["tenure_months"], errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"], errors="coerce")
    total = pd.to_numeric(raw["total_billed_inr"], errors="coerce")
    in_range = tenure.between(1, 72) & (charges > 0)               # only these rows can be checked for the billing total
    plan_ids = raw["plan_id"].str.strip()
    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", int(raw.duplicated().sum())),
        ("key_duplicate_rows_after_exact", int(no_exact["subscriber_id"].duplicated().sum())),
        ("missing_tenure_months", int(is_missing_text(raw["tenure_months"]).sum())),
        ("missing_monthly_charges_inr", int(is_missing_text(raw["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d", int(is_missing_text(raw["support_calls_30d"]).sum())),
        ("missing_plan_id", int(is_missing_text(raw["plan_id"]).sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique())),     # raw strings, whitespace and case included
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", int((tenure.notna() & ~tenure.between(1, 72)).sum())),
        ("monthly_charges_not_positive", int((charges <= 0).sum())),
        ("billing_total_mismatch", int((in_range & (total != tenure * charges)).sum())),
        ("unparseable_signup_date", int(pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum())),
        ("unknown_plan_id", int((~is_missing_text(raw["plan_id"]) & ~plan_ids.isin(plans["plan_id"])).sum())),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


# --------------------------------------------------------------------------------------
# 3. Clean the subscribers: ten rules in a fixed order, on a copy, so the run is repeatable
# --------------------------------------------------------------------------------------
def clean_subscribers(raw, plans):
    """Return (clean_dataframe, rejected_dataframe, counts). The input is never modified."""
    df = raw.copy()
    counts = {}

    # rule 1: trim every column and collapse repeated inner spaces
    for col in df.columns:
        df[col] = df[col].str.strip().str.replace(r"\s+", " ", regex=True)

    # rule 2: placeholders become missing everywhere except cancellation_reason (empty = did not cancel)
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].mask(df[col].isin(MISSING_TOKENS))

    # rule 3: tidy the text columns
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-", regex=False)
                      .replace({"mnth-to-month": "month-to-month"}))
    df["city"] = df["city"].str.title()

    # rule 4: drop exact duplicates, then keep the latest row for every repeated subscriber_id
    before = len(df)
    df = df.drop_duplicates()
    counts["exact_duplicates_dropped"] = before - len(df)
    before = len(df)
    df = df.reset_index(drop=True)
    df["_file_order"] = range(len(df))
    df = (df.sort_values(["last_updated", "_file_order"])          # latest last_updated last; ties: later in file last
            .drop_duplicates("subscriber_id", keep="last")
            .drop(columns="_file_order"))
    counts["stale_key_duplicates_dropped"] = before - len(df)

    # rule 5: reject rows whose plan_id is missing or not in plans.csv
    missing_plan = df["plan_id"].isna()
    unknown_plan = ~missing_plan & ~df["plan_id"].isin(plans["plan_id"])
    rejected = pd.concat([
        pd.DataFrame({"entity": "subscriber", "record_id": df.loc[missing_plan, "subscriber_id"],
                      "reason": "missing_plan_id"}),
        pd.DataFrame({"entity": "subscriber", "record_id": df.loc[unknown_plan, "subscriber_id"],
                      "reason": "unknown_plan_id"}),
    ])
    df = df[~(missing_plan | unknown_plan)].copy()
    counts["rejected_subscribers"] = len(rejected)

    # rule 6: numbers; impossible tenure and impossible charges become missing
    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr",
                "retention_offer_declined", "churned"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.loc[~df["tenure_months"].between(1, 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan

    # rule 7: impute (and remember which values were imputed)
    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[col + "_imputed"] = df[col].isna()
    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)

    # rule 8: signup date as YYYY-MM-DD, unreadable dates become empty and are flagged
    parsed = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")

    # rule 9: flag rows where the billed total does not match tenure x charges (only rows with real values)
    checkable = ~(df["tenure_months_imputed"] | df["monthly_charges_inr_imputed"])
    df["billing_mismatch"] = checkable & (df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"])

    # rule 10: sort, cast the whole-number columns to int, keep the exact column order
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[col] = df[col].astype(int)
    df["cancellation_reason"] = df["cancellation_reason"].fillna("")
    counts["imputed_tenure_months"] = int(df["tenure_months_imputed"].sum())
    counts["imputed_monthly_charges_inr"] = int(df["monthly_charges_inr_imputed"].sum())
    counts["imputed_support_calls_30d"] = int(df["support_calls_30d_imputed"].sum())
    counts["billing_mismatch_flagged"] = int(df["billing_mismatch"].sum())
    counts["signup_date_invalid_flagged"] = int(df["signup_date_invalid"].sum())
    return df[FINAL_COLUMNS], rejected.reset_index(drop=True), counts


def write_subscribers(df):
    os.makedirs("data/clean", exist_ok=True)
    df.to_csv(CLEAN_SUBS, index=False)
    with open(CLEAN_SUBS, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# --------------------------------------------------------------------------------------
# 6. What did the imputation choice cost? Hide 200 known charges and guess them three ways
# --------------------------------------------------------------------------------------
def imputation_experiment(clean):
    known = clean[~clean["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    rng = random.Random(7)
    hidden_idx = rng.sample(range(len(known)), 200)
    hidden = known.loc[hidden_idx]
    rest = known.drop(index=hidden_idx)                              # imputing uses only the remaining rows
    truth = hidden["monthly_charges_inr"]
    guesses = {
        "global_mean": pd.Series(rest["monthly_charges_inr"].mean(), index=hidden.index),
        "global_median": pd.Series(rest["monthly_charges_inr"].median(), index=hidden.index),
        "plan_median": hidden["plan_id"].map(rest.groupby("plan_id")["monthly_charges_inr"].median()),
    }
    rows = [(name, round(float((truth - guess).abs().mean()), 2)) for name, guess in guesses.items()]
    return pd.DataFrame(rows, columns=["strategy", "mae_inr"])


# --------------------------------------------------------------------------------------
def validation_report(raw, clean_text):
    rows = []
    for stage, records in (("raw", raw), ("clean", clean_text)):
        counts, bad_rows = validate_all(records.to_dict("records"))
        for (field, rule), n in sorted(counts.items()):
            rows.append((stage, field, rule, n))
        rows.append((stage, "ALL", "rows_with_any_violation", bad_rows))
    return pd.DataFrame(rows, columns=["stage", "field", "rule", "violations"])


def main():
    os.makedirs("outputs", exist_ok=True)
    raw = read_raw()
    plans = pd.read_csv(PLANS_PATH, dtype=str, keep_default_na=False)

    audit_subscribers(raw, plans).to_csv("outputs/audit_report.csv", index=False)          # step 1: audit

    # steps 3-4: clean twice in the same script and compare the SHA-256 of the output file
    clean, rejected_subs, counts = clean_subscribers(raw, plans)
    sha1 = write_subscribers(clean)
    clean_again, _, _ = clean_subscribers(raw, plans)
    sha2 = write_subscribers(clean_again)
    assert sha1 == sha2, "cleaning is not repeatable"

    # tickets: fetch (nothing really sleeps), drop repeats, drop tickets of rejected subscribers
    rows, _ = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    unique, _ = drop_duplicate_tickets(rows)
    tickets = pd.DataFrame(unique, columns=TICKET_COLUMNS)
    good_ids = set(clean["subscriber_id"])
    orphan_tickets = tickets[~tickets["subscriber_id"].isin(good_ids)]
    tickets = tickets[tickets["subscriber_id"].isin(good_ids)].copy()
    tickets["created_at"] = pd.to_datetime(tickets["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    tickets = tickets.sort_values("ticket_id").reset_index(drop=True)
    tickets.to_csv(CLEAN_TICKETS, index=False)                       # open tickets keep an empty resolution_hours

    usage = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)
    orphan_usage = usage[~usage["subscriber_id"].isin(good_ids)]
    usage = usage[usage["subscriber_id"].isin(good_ids)]
    usage.to_csv(CLEAN_USAGE, index=False)

    rejected = pd.concat([
        rejected_subs,
        pd.DataFrame({"entity": "ticket", "record_id": orphan_tickets["ticket_id"], "reason": "orphan_subscriber"}),
        pd.DataFrame({"entity": "monthly_usage",
                      "record_id": orphan_usage["subscriber_id"] + "|" + orphan_usage["month"],
                      "reason": "orphan_subscriber"}),
    ])
    rejected.to_csv("outputs/rejected_rows.csv", index=False)

    log = dict(counts)
    log.update({"subscribers_out": len(clean), "tickets_out": len(tickets), "usage_rows_out": len(usage),
                "rejected_tickets": len(orphan_tickets), "rejected_usage_rows": len(orphan_usage),
                "sha256_run1": sha1, "sha256_run2": sha2})
    order = ["exact_duplicates_dropped", "stale_key_duplicates_dropped", "rejected_subscribers",
             "imputed_tenure_months", "imputed_monthly_charges_inr", "imputed_support_calls_30d",
             "billing_mismatch_flagged", "signup_date_invalid_flagged", "subscribers_out", "tickets_out",
             "usage_rows_out", "rejected_tickets", "rejected_usage_rows", "sha256_run1", "sha256_run2"]
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump({k: log[k] for k in order}, f, indent=2)

    # step 5: validate the raw records and the cleaned records (read back as strings)
    clean_text = pd.read_csv(CLEAN_SUBS, dtype=str, keep_default_na=False)
    validation_report(raw, clean_text).to_csv("outputs/validation_report.csv", index=False)

    imputation_experiment(clean).to_csv("outputs/imputation_experiment.csv", index=False)
    print("Part A done:", {k: log[k] for k in order[:3]})


if __name__ == "__main__":
    main()