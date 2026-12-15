"""Part E5: urgency-only and risk-aware priority queues.  Usage: python part_e_queue.py
Needs outputs/extraction_results.csv (E1), outputs/churn_scores.csv and outputs/chosen_threshold.json (D)."""
import json
import os

import pandas as pd

URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
BAND_RANK = {"High": 0, "Medium": 1, "Low": 2}
QUEUE_SIZE = 25


def build_table():
    ext = pd.read_csv("outputs/extraction_results.csv")
    ext = ext[ext["status"] == "accepted"]
    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv("outputs/churn_scores.csv")
    table = (ext.merge(tickets, on="ticket_id", how="left")
                .merge(scores, on="subscriber_id", how="left"))
    return table


def build_queues(table):
    rows = table.to_dict("records")
    urgency_only = sorted(rows, key=lambda r: (URGENCY_RANK[r["urgency"]], r["created_at"], r["ticket_id"]))
    risk_aware = sorted(rows, key=lambda r: (URGENCY_RANK[r["urgency"]], BAND_RANK[r["risk_band"]],
                                             r["created_at"], r["ticket_id"]))
    return urgency_only[:QUEUE_SIZE], risk_aware[:QUEUE_SIZE]


def churn_rate(queue, churned):
    ids = sorted({r["subscriber_id"] for r in queue})
    return len(ids), round(float(churned.loc[ids].mean()), 4)


def main():
    os.makedirs("outputs", exist_ok=True)
    table = build_table()
    features = pd.read_csv("outputs/subscriber_features.csv").set_index("subscriber_id")
    churned = features["churned"]
    base = round(float(churned.mean()), 4)

    urgency_only, risk_aware = build_queues(table)
    pd.DataFrame(risk_aware)[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band",
                              "churn_probability"]].to_csv("outputs/priority_queue.csv", index=False)

    n_u, rate_u = churn_rate(urgency_only, churned)
    n_r, rate_r = churn_rate(risk_aware, churned)
    result = {
        "base_churn_rate": base,
        "urgency_only_distinct_subscribers": n_u,
        "urgency_only_churn_rate": rate_u,
        "risk_aware_distinct_subscribers": n_r,
        "risk_aware_churn_rate": rate_r,
        "risk_aware_lift": round(rate_r / base, 2),
        "urgency_only_low_band_tickets": sum(r["risk_band"] == "Low" for r in urgency_only),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print("accepted tickets:", len(table), "| threshold used by Part D:",
          json.load(open("outputs/chosen_threshold.json"))["threshold"])
    print(json.dumps(result, indent=2))
    print(pd.read_csv("outputs/priority_queue.csv").head(5).to_string(index=False))
    print("risk bands in risk-aware queue:", pd.DataFrame(risk_aware)["risk_band"].value_counts().to_dict())
    print("risk bands in urgency-only queue:", pd.DataFrame(urgency_only)["risk_band"].value_counts().to_dict())


if __name__ == "__main__":
    main()