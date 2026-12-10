"""Part C: statistical evidence on the clean tickets.

Closed tickets = rows of data/clean/tickets.csv with a non-empty resolution_hours.
Usage:  python part_c_stats.py
Writes descriptives.csv, outliers.csv, sampling.csv, clt.json, hypothesis_tests.csv,
confidence_intervals.csv and error_rates.csv into outputs/.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

METRO = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
ALPHA = 0.05


def load_closed(path="data/clean/tickets.csv"):
    """Closed tickets in the row order of the file."""
    df = pd.read_csv(path)
    closed = df[df["resolution_hours"].notna()].copy()
    closed["created_at"] = pd.to_datetime(closed["created_at"])
    return closed.reset_index(drop=True)


def descriptives(values):
    s = pd.Series(values)
    rows = [
        ("n", len(s)),
        ("mean", s.mean()),
        ("median", s.median()),
        ("std_sample", s.std(ddof=1)),
        ("std_population", s.std(ddof=0)),
        ("skew", s.skew()),
        ("q1", s.quantile(0.25)),
        ("q3", s.quantile(0.75)),
    ]
    return pd.DataFrame(
        [(m, v if m == "n" else round(float(v), 2)) for m, v in rows],
        columns=["metric", "value"],
        dtype=object,
    )


def outliers(values):
    s = pd.Series(values)
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    rows = []
    for k in (1.0, 1.5, 3.0):
        rows.append(("iqr", k, int((s > q3 + k * iqr).sum())))
    z = (s - s.mean()) / s.std(ddof=0)
    rows.append(("zscore", 3, int((z.abs() > 3).sum())))
    return pd.DataFrame(rows, columns=["method", "parameter", "count"])


def city_tvd(sample, population):
    ps = sample["city"].value_counts(normalize=True)
    pp = population["city"].value_counts(normalize=True)
    cities = pp.index.union(ps.index)
    return 0.5 * float(np.abs(ps.reindex(cities, fill_value=0) - pp.reindex(cities, fill_value=0)).sum())


def sampling(df):
    pop_mean = df["resolution_hours"].mean()
    samples = {
        "srs": df.sample(400, random_state=7),
        "stratified": df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7),
        "convenience": df.sort_values(["city", "ticket_id"]).head(400),
    }
    rows = []
    for name, smp in samples.items():
        rows.append((name, len(smp), round(abs(smp["resolution_hours"].mean() - pop_mean), 4),
                     round(city_tvd(smp, df), 4)))
    return pd.DataFrame(rows, columns=["method", "n", "mean_error", "city_tvd"])


def clt(values):
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    se = values.std(ddof=0) / np.sqrt(50)
    emp = means.std(ddof=1)
    return {
        "empirical_sd_of_means": round(float(emp), 4),
        "theoretical_se": round(float(se), 4),
        "ratio": round(float(emp / se), 4),
        "skew_of_means": round(float(pd.Series(means).skew()), 4),
        "skew_of_population": round(float(pd.Series(values).skew()), 4),
    }


def t_two_sided(t, df):
    return float(2 * stats.t.sf(abs(t), df))


def decide(p):
    return "reject_H0" if p < ALPHA else "fail_to_reject_H0"


def hypothesis_tests(df, agents):
    rows = []
    x = df["resolution_hours"].to_numpy(dtype=float)

    # T1 one-sample t test against 24 hours
    n = len(x)
    t1 = (x.mean() - 24) / (x.std(ddof=1) / np.sqrt(n))
    p1 = t_two_sided(t1, n - 1)
    rows.append(("T1", "one-sample t: mean resolution hours = 24", t1, n - 1, p1, decide(p1)))

    # T2 weekday vs weekend, Welch standard error with n1 + n2 - 2 degrees of freedom
    weekday = df.loc[df["created_at"].dt.day_of_week < 5, "resolution_hours"].to_numpy(dtype=float)
    weekend = df.loc[df["created_at"].dt.day_of_week >= 5, "resolution_hours"].to_numpy(dtype=float)
    n1, n2 = len(weekday), len(weekend)
    t2 = (weekday.mean() - weekend.mean()) / np.sqrt(weekday.var(ddof=1) / n1 + weekend.var(ddof=1) / n2)
    p2 = t_two_sided(t2, n1 + n2 - 2)
    rows.append(("T2", "two-sample t: weekday vs weekend mean resolution hours", t2, n1 + n2 - 2, p2, decide(p2)))

    # T3 paired t test on the 30 agents
    d = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
    t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    p3 = t_two_sided(t3, len(d) - 1)
    rows.append(("T3", "paired t: hours_before - hours_after per agent", t3, len(d) - 1, p3, decide(p3)))

    # T4 one-way ANOVA across the four metro cities
    metro = df[df["city"].isin(METRO)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"].to_numpy(dtype=float) for c in METRO]
    big_n, k = sum(len(g) for g in groups), len(groups)
    grand = np.concatenate(groups).mean()
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
    f = (ssb / (k - 1)) / (ssw / (big_n - k))
    p4 = float(stats.f.sf(f, k - 1, big_n - k))
    rows.append(("T4", "one-way ANOVA: mean resolution hours across four metro cities", f, k - 1, p4, decide(p4)))

    # T5 chi-square test of independence, city vs channel
    table = pd.crosstab(metro["city"], metro["channel"])
    chi2, p5, dof, _ = stats.chi2_contingency(table.to_numpy())
    rows.append(("T5", "chi-square: channel mix independent of city", chi2, dof, float(p5), decide(p5)))

    out = pd.DataFrame(rows, columns=["test_id", "description", "statistic", "df", "p_value", "decision"])
    out["statistic"] = out["statistic"].astype(float).round(4)
    return out


def confidence_intervals(df):
    rows = []
    for city in METRO:
        v = df.loc[df["city"] == city, "resolution_hours"].to_numpy(dtype=float)
        n = len(v)
        half = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
        rows.append((city, n, round(v.mean(), 2), round(v.mean() - half, 2), round(v.mean() + half, 2)))
    return pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"])


def error_rates(values, studies=2000):
    rows = []
    for true_mean, size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        pop = values - values.mean() + true_mean
        rng = np.random.default_rng(11)
        crit = stats.t.ppf(0.975, size - 1)
        rejects = 0
        for _ in range(studies):
            s = rng.choice(pop, size=size, replace=True)
            t = (s.mean() - 24) / (s.std(ddof=1) / np.sqrt(size))
            rejects += abs(t) > crit
        rows.append((true_mean, size, round(rejects / studies, 4)))
    return pd.DataFrame(rows, columns=["true_mean", "sample_size", "rejection_rate"])


def main():
    os.makedirs("outputs", exist_ok=True)
    df = load_closed()
    agents = pd.read_csv("data/agents.csv")
    values = df["resolution_hours"].to_numpy(dtype=float)

    descriptives(values).to_csv("outputs/descriptives.csv", index=False)
    outliers(values).to_csv("outputs/outliers.csv", index=False)
    sampling(df).to_csv("outputs/sampling.csv", index=False)
    with open("outputs/clt.json", "w", encoding="utf-8") as fh:
        json.dump(clt(values), fh, indent=2)
    hypothesis_tests(df, agents).to_csv("outputs/hypothesis_tests.csv", index=False)
    confidence_intervals(df).to_csv("outputs/confidence_intervals.csv", index=False)
    error_rates(values).to_csv("outputs/error_rates.csv", index=False)

    for name in ["descriptives.csv", "outliers.csv", "sampling.csv", "hypothesis_tests.csv",
                 "confidence_intervals.csv", "error_rates.csv"]:
        print("---", name)
        print(pd.read_csv("outputs/" + name).to_string(index=False))
    print("--- clt.json")
    print(open("outputs/clt.json", encoding="utf-8").read())


if __name__ == "__main__":
    main()