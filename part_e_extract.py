"""Part E1: validated ticket extraction with retries.  Usage: python part_e_extract.py
Runs offline against mock_llm.mock_extract."""
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical",
                     "sim": "technical", "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    """Returns a dict with status, attempts, failure_reason, result and the prompt lengths sent."""
    feedback = ""
    prompt_chars = 0
    failure = None
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as exc:
            failure, detail = "parse", str(exc)
        else:
            problems = check(result)
            if not problems:
                return {"status": "accepted", "attempts": attempt, "failure_reason": "",
                        "result": result, "prompt_chars": prompt_chars}
            failure, detail = "validation", "; ".join(problems)
        feedback = "Your previous response was invalid: %s. Return only the JSON object." % detail
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": failure,
            "result": None, "prompt_chars": prompt_chars}


def load_sample(path="data/clean/tickets.csv", n=300):
    df = pd.read_csv(path).sort_values("ticket_id").head(n)
    return df.reset_index(drop=True)


def run(sample, max_attempts):
    return [extract(row.ticket_id, clean_for_prompt(row.text), max_attempts)
            for row in sample.itertuples()]


def main():
    os.makedirs("outputs", exist_ok=True)
    sample = load_sample()
    n = len(sample)

    tradeoff, by_attempts = [], {}
    for m in (1, 2, 3):
        runs = run(sample, m)
        by_attempts[m] = runs
        tradeoff.append((m, sum(r["status"] == "accepted" for r in runs),
                         sum(r["status"] == "rejected" for r in runs),
                         round(sum(r["attempts"] for r in runs) / n, 4),
                         sum(r["prompt_chars"] for r in runs)))
    pd.DataFrame(tradeoff, columns=["max_attempts", "accepted", "rejected", "mean_attempts",
                                    "prompt_chars"]).to_csv("outputs/extraction_tradeoff.csv", index=False)

    runs2 = by_attempts[2]
    rows = []
    for t, r in zip(sample.itertuples(), runs2):
        res = r["result"] or {}
        rows.append((t.ticket_id, r["status"], r["attempts"], r["failure_reason"],
                     res.get("issue_type", ""), res.get("urgency", "")))
    pd.DataFrame(rows, columns=["ticket_id", "status", "attempts", "failure_reason", "issue_type",
                                "urgency"]).to_csv("outputs/extraction_results.csv", index=False)

    before = int(sample["text"].str.len().sum())
    after = int(sample["text"].map(clean_for_prompt).str.len().sum())
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as fh:
        json.dump({"chars_before": before, "chars_after": after,
                   "reduction_pct": round(100 * (before - after) / before, 2)}, fh, indent=2)

    accepted = [(t, r) for t, r in zip(sample.itertuples(), runs2) if r["status"] == "accepted"]
    agree = sum(r["result"]["issue_type"] == CATEGORY_TO_ISSUE[t.category] for t, r in accepted)
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as fh:
        json.dump({"accepted": len(accepted), "issue_type_agreement": round(agree / len(accepted), 4)},
                  fh, indent=2)

    for name in ["extraction_tradeoff.csv", "prompt_cleaning.json", "extraction_quality.json"]:
        print("---", name)
        print(open("outputs/" + name, encoding="utf-8").read())
    print("--- extraction_results.csv status/attempts")
    print(pd.read_csv("outputs/extraction_results.csv").groupby(["status", "attempts", "failure_reason"],
                                                                 dropna=False).size())


if __name__ == "__main__":
    main()