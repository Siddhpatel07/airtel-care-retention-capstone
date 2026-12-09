"""Part B, Task 4: do three engines give the same answers? SQLite (the database), pandas and DuckDB.

ROUNDING NOTE: SQL rounds an exact half away from zero (-15.625 -> -15.63), while pandas/NumPy round an
exact half to the even digit (-15.625 -> -15.62). So two engines can differ by exactly 0.01 on an exact
half (for example S1861 in q08: SQLite -15.63 against pandas -15.62). Numbers are therefore compared with
abs(a - b) <= 0.01 + 1e-9. A plain abs(a - b) <= 0.01 fails on that pair, because floating-point error makes
abs(-15.63 - -15.62) equal 0.010000000000001563.

Run from the repository root, after build_db.py and run_queries.py:   python part_b_reconcile.py
Writes: outputs/subscriber_features.csv (a copy of q09's output), outputs/sql_pandas_reconciliation.csv,
        outputs/q01_unpaged_rows.txt, outputs/engine_comparison.csv
"""
import os
import re
import shutil
import time

import duckdb
import numpy as np
import pandas as pd

from build_db import connect

TOLERANCE = 0.01 + 1e-9


def load_queries(path="queries.sql"):
    """Split queries.sql at its '-- name: <name>' lines into {name: sql_text}."""
    with open(path, encoding="utf-8") as f:
        parts = re.split(r"^-- name: (\w+)\s*$", f.read(), flags=re.M)
    return {parts[i]: parts[i + 1].strip().rstrip(";") for i in range(1, len(parts), 2)}


def frames_match(sql_df, other_df):
    """Same shape, equal text columns, numeric columns within the tolerance (compared by position)."""
    if sql_df.shape != other_df.shape:
        return False
    for i in range(sql_df.shape[1]):
        a, b = sql_df.iloc[:, i], other_df.iloc[:, i]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            if not np.isclose(a.astype(float), b.astype(float), atol=TOLERANCE, rtol=0, equal_nan=True).all():
                return False
        elif not (a.astype(str).values == b.astype(str).values).all():
            return False
    return True


# ---------------------------------------------------------------- the same questions in pandas
def q02_pandas(subs, plans):
    joined = subs.merge(plans, on="plan_id", how="inner")
    out = joined.groupby("plan_id").agg(subscribers=("subscriber_id", "count"),
                                        avg_charges_inr=("monthly_charges_inr", "mean"),
                                        churned=("churned", "sum")).reset_index()
    out["avg_charges_inr"] = out["avg_charges_inr"].round(2)
    out["churn_rate_pct"] = (100.0 * out["churned"] / out["subscribers"]).round(2)
    return out[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].sort_values("plan_id").reset_index(drop=True)


def q03_pandas(subs, plans):
    joined = plans.merge(subs, on="plan_id", how="left")                     # keeps plans nobody uses
    out = joined.groupby(["plan_id", "plan_name"]).agg(subscribers=("subscriber_id", "count")).reset_index()
    return out.sort_values("plan_id").reset_index(drop=True)                 # count() ignores the empty P08 row


def q05_pandas(tickets):
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(billing) + len(router), "n_union": len(billing | router),
                          "n_intersect": len(billing & router), "n_billing_only": len(billing - router)}])


def q07_pandas(subs):
    d = subs[["city", "subscriber_id", "monthly_charges_inr"]].sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
    g = d.groupby("city")
    d["row_num"] = g.cumcount() + 1
    d["rnk"] = g["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    d["dense_rnk"] = g["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    d["city_avg_charges_inr"] = g["monthly_charges_inr"].transform("mean").round(2)
    return d[d["row_num"] <= 3].reset_index(drop=True)


def q08_pandas(usage):
    d = usage.sort_values(["subscriber_id", "month"]).copy()
    g = d.groupby("subscriber_id")["data_gb"]
    d["prev_gb"] = g.shift(1)                                                # LAG
    d["avg_3m"] = g.transform(lambda s: s.rolling(3, min_periods=1).mean())  # 3-month moving average
    oct_ = d[d["month"] == "2026-10"]
    return pd.DataFrame({"subscriber_id": oct_["subscriber_id"].values,
                         "usage_oct_gb": oct_["data_gb"].values,
                         "usage_sep_gb": oct_["prev_gb"].values,
                         "usage_change_pct": ((oct_["data_gb"] - oct_["prev_gb"]) * 100.0 / oct_["prev_gb"]).round(2).values,
                         "usage_3m_avg_gb": oct_["avg_3m"].round(2).values})


# ---------------------------------------------------------------- DuckDB runs the SQL on DataFrames
def duckdb_run(sql, **tables):
    for name, frame in tables.items():
        duckdb.register(name, frame)
    return duckdb.sql(sql).df()


def seconds(function, repeats=3):
    """Average wall-clock seconds over a few runs (informational only; the tables are small)."""
    start = time.perf_counter()
    for _ in range(repeats):
        function()
    return round((time.perf_counter() - start) / repeats, 4)


def main():
    # the feature table for Part D is a copy of q09's output, written earlier by run_queries.py
    if not os.path.exists("outputs/sql_q09_features.csv"):
        raise SystemExit("outputs/sql_q09_features.csv is missing: run  python run_queries.py  first")
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    queries = load_queries()
    conn = connect()
    run_sql = lambda name: pd.read_sql_query(queries[name], conn)
    subs = pd.read_csv("data/clean/subscribers.csv", keep_default_na=False)
    plans = pd.read_csv("data/plans.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")

    pairs = [("q02_plan_summary", "pandas", q02_pandas(subs, plans)),
             ("q03_plan_leftjoin", "pandas", q03_pandas(subs, plans)),
             ("q05_set_operations", "pandas", q05_pandas(tickets)),
             ("q07_top_per_city", "pandas", q07_pandas(subs)),
             ("q08_usage_trend", "pandas", q08_pandas(usage)),
             ("q07_top_per_city", "duckdb", duckdb_run(queries["q07_top_per_city"], subscribers=subs))]
    rows = []
    for name, engine, other in pairs:
        sql_result = run_sql(name)
        rows.append({"query": name.split("_")[0], "engine": engine, "rows_sql": len(sql_result),
                     "rows_other": len(other), "match": frames_match(sql_result, other)})
    report = pd.DataFrame(rows)
    report["match"] = report["match"].astype(str).str.lower()           # true / false, like constraint_tests.csv
    report.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

    # q01 again, without its LIMIT / OFFSET clause: how many rows match the filter in total?
    unpaged = re.sub(r"\bLIMIT\s+\d+(\s+OFFSET\s+\d+)?", "", queries["q01_filter"], flags=re.I)
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write("%d\n" % len(pd.read_sql_query(unpaged, conn)))

    timing = [("sqlite", "q07", seconds(lambda: run_sql("q07_top_per_city"))),
              ("sqlite", "q08", seconds(lambda: run_sql("q08_usage_trend"))),
              ("pandas", "q07", seconds(lambda: q07_pandas(subs))),
              ("pandas", "q08", seconds(lambda: q08_pandas(usage))),
              ("duckdb", "q07", seconds(lambda: duckdb_run(queries["q07_top_per_city"], subscribers=subs))),
              ("duckdb", "q08", seconds(lambda: duckdb_run(queries["q08_usage_trend"], monthly_usage=usage)))]
    pd.DataFrame(timing, columns=["engine", "query", "seconds"]).to_csv("outputs/engine_comparison.csv", index=False)
    conn.close()
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()