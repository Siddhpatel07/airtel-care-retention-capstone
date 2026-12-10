"""Part D: churn model, leakage check, imbalance handling, outreach threshold and scores.

Reads outputs/subscriber_features.csv (written by part_b_reconcile.py) in its file order.
Every random choice uses seed 42.  Usage:  python part_d_model.py
"""
import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
           "tickets_90d", "avg_resolution_hours", "high_priority_tickets",
           "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
CANDIDATES = NUMERIC + CATEGORICAL
LEAKS = ["retention_offer_declined", "cancellation_reason"]

CONTACT_COST = 500
SAVE_RATE = 0.35
SAVED_VALUE = 4800
THRESHOLDS = [round(t, 2) for t in np.arange(0.10, 0.7001, 0.05)]


def cv_splitter():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def lr_pipeline(**kwargs):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000, random_state=SEED, **kwargs))


def load():
    df = pd.read_csv("outputs/subscriber_features.csv")
    df[["tickets_90d", "high_priority_tickets"]] = df[["tickets_90d", "high_priority_tickets"]].fillna(0)
    X = pd.get_dummies(df[CANDIDATES], columns=CATEGORICAL, drop_first=True).astype(float)
    y = df["churned"]
    return df, X, y


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)


def split_and_baseline(X, y):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    base = {
        "train_rows": int(len(X_tr)), "test_rows": int(len(X_te)),
        "train_churners": int(y_tr.sum()), "test_churners": int(y_te.sum()),
        "lazy_accuracy": round(float((y_te == 0).mean()), 4),
        "lazy_recall": 0,
    }
    return X_tr, X_te, y_tr, y_te, base


def leakage_scan(df):
    cols = {c: df[c] for c in NUMERIC}
    cols["avg_resolution_hours"] = df["avg_resolution_hours"].fillna(df["avg_resolution_hours"].median())
    cols["retention_offer_declined"] = df["retention_offer_declined"]
    cols["cancellation_reason"] = df["cancellation_reason"].notna().astype(int)
    rows = []
    for name, col in cols.items():
        a = roc_auc_score(df["churned"], col)
        auc = max(a, 1 - a)
        rows.append((name, round(auc, 4), bool(auc >= 0.90)))
    return pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"])


def coef_summary(pipe, names):
    coefs = pd.Series(pipe[-1].coef_[0], index=names)
    top = coefs.abs().idxmax()
    others = coefs.drop(top).abs()
    return float(coefs.abs().max()), float(others.median())


def leakage_model_comparison(df, X_tr, X_te, y_tr, y_te):
    leak = pd.DataFrame({
        "retention_offer_declined": df["retention_offer_declined"].astype(float),
        "cancellation_reason": df["cancellation_reason"].notna().astype(float),
    })
    rows = []
    for variant, tr, te in [
        ("clean", X_tr, X_te),
        ("with_leaks", pd.concat([X_tr, leak.loc[X_tr.index]], axis=1),
         pd.concat([X_te, leak.loc[X_te.index]], axis=1)),
    ]:
        pipe = lr_pipeline().fit(tr, y_tr)
        auc = roc_auc_score(y_te, pipe.predict_proba(te)[:, 1])
        largest, other_median = coef_summary(pipe, list(tr.columns))
        rows.append((variant, round(auc, 4), round(largest, 4), round(other_median, 4)))
    return pd.DataFrame(rows, columns=["variant", "test_auc", "largest_abs_coefficient",
                                       "median_abs_other_coefficients"])


def model_zoo():
    return {
        "lr": LogisticRegression(max_iter=1000, random_state=SEED),
        "knn_k3": KNeighborsClassifier(n_neighbors=3),
        "knn_k5": KNeighborsClassifier(n_neighbors=5),
        "knn_k7": KNeighborsClassifier(n_neighbors=7),
        "knn_k9": KNeighborsClassifier(n_neighbors=9),
        "knn_k11": KNeighborsClassifier(n_neighbors=11),
        "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),
        "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=SEED),
        "dt_gini": DecisionTreeClassifier(criterion="gini", random_state=SEED),
        "dt_entropy_d4": DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED),
        "rf_10": RandomForestClassifier(n_estimators=10, random_state=SEED),
        "rf_20": RandomForestClassifier(n_estimators=20, random_state=SEED),
        "rf_50": RandomForestClassifier(n_estimators=50, random_state=SEED),
        "rf_100": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "gb_lr0.1": GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=SEED),
        "gb_lr0.5": GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=SEED),
    }


def model_comparison(X_tr, y_tr):
    rows = []
    for name, model in model_zoo().items():
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
        res = cross_validate(pipe, X_tr, y_tr, cv=cv_splitter(),
                             scoring={"f1": "f1", "auc": "roc_auc", "acc": "accuracy"},
                             return_train_score=True, n_jobs=1)
        auc_m, auc_s = res["test_auc"].mean(), res["test_auc"].std(ddof=1)
        rows.append((name,
                     res["test_f1"].mean(), res["test_f1"].std(ddof=1),
                     auc_m, auc_s, auc_m - 2 * auc_s, auc_m + 2 * auc_s,
                     res["test_acc"].mean(), res["train_acc"].mean(),
                     res["fit_time"].mean()))
    cols = ["model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std", "cv_auc_low",
            "cv_auc_high", "cv_accuracy_mean", "train_accuracy_mean", "fit_seconds_mean"]
    return pd.DataFrame(rows, columns=cols).round(4)


def imbalance(X_tr, X_te, y_tr, y_te):
    imputer = SimpleImputer(strategy="median").fit(X_tr)
    scaler = StandardScaler().fit(imputer.transform(X_tr))
    Xs_tr = scaler.transform(imputer.transform(X_tr))
    Xs_te = scaler.transform(imputer.transform(X_te))
    Xs_sm, y_sm = SMOTE(random_state=SEED).fit_resample(Xs_tr, y_tr)
    plans = {
        "none": (Xs_tr, y_tr, {}),
        "class_weight_balanced": (Xs_tr, y_tr, {"class_weight": "balanced"}),
        "smote": (Xs_sm, y_sm, {}),
    }
    rows = []
    for name, (Xf, yf, kw) in plans.items():
        model = LogisticRegression(max_iter=1000, random_state=SEED, **kw).fit(Xf, yf)
        pred = model.predict(Xs_te)
        proba = model.predict_proba(Xs_te)[:, 1]
        rows.append((name, accuracy_score(y_te, pred), precision_score(y_te, pred, zero_division=0),
                     recall_score(y_te, pred), f1_score(y_te, pred), roc_auc_score(y_te, proba)))
    table = pd.DataFrame(rows, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"]).round(4)
    return table, int(len(y_sm)), int(y_sm.sum())


def net_value(tp, fp, cost=CONTACT_COST):
    return tp * SAVE_RATE * SAVED_VALUE - (tp + fp) * cost


def threshold_table(X_tr, X_te, y_tr, y_te):
    pipe = lr_pipeline().fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]
    y = y_te.to_numpy()
    rows, doubled = [], []
    for t in THRESHOLDS:
        contact = proba >= t
        tp = int((contact & (y == 1)).sum())
        fp = int((contact & (y == 0)).sum())
        fn = int((~contact & (y == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        rows.append((t, tp, fp, fn, round(precision, 4), round(recall, 4), round(f1, 4),
                     round(net_value(tp, fp), 2)))
        doubled.append((t, round(net_value(tp, fp, cost=2 * CONTACT_COST), 2)))
    table = pd.DataFrame(rows, columns=["threshold", "tp", "fp", "fn", "precision", "recall",
                                        "f1", "net_value_inr"])
    doubled = pd.DataFrame(doubled, columns=["threshold", "net_value_inr_cost_1000"])
    return table, doubled


def choose_threshold(table):
    best = table.loc[table["net_value_inr"].idxmax()]  # first maximum = lowest threshold
    f1_exact = 2 * table["tp"] / (2 * table["tp"] + table["fp"] + table["fn"])
    f1_best = table.loc[f1_exact.idxmax()]  # first maximum = lower threshold on a tie
    return {
        "threshold": float(best["threshold"]),
        "net_value_inr": float(best["net_value_inr"]),
        "f1_optimal_threshold": float(f1_best["threshold"]),
        "net_value_at_f1_optimal_inr": float(f1_best["net_value_inr"]),
    }


def coefficients(X_tr, y_tr):
    pipe = lr_pipeline().fit(X_tr, y_tr)
    return pd.DataFrame({"feature": list(X_tr.columns),
                         "coefficient": pipe[-1].coef_[0].round(4)})


def score_everyone(df, X, y, threshold):
    oof = cross_val_predict(lr_pipeline(), X, y, cv=cv_splitter(), method="predict_proba")[:, 1]
    prob = np.round(oof, 4)
    band = np.where(prob >= threshold, "High", np.where(prob >= threshold / 2, "Medium", "Low"))
    scores = pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": prob,
                           "risk_band": band})
    rows_per_band = scores["risk_band"].value_counts().to_dict()
    rate = y.groupby(scores["risk_band"]).mean().round(4).to_dict()
    summary = {
        "oof_roc_auc": round(float(roc_auc_score(y, oof)), 4),
        "threshold": threshold,
        "rows_per_band": {b: int(rows_per_band.get(b, 0)) for b in ["High", "Medium", "Low"]},
        "churn_rate_per_band": {b: float(rate.get(b, 0.0)) for b in ["High", "Medium", "Low"]},
    }
    return scores, summary


def main():
    os.makedirs("outputs", exist_ok=True)
    df, X, y = load()
    X_tr, X_te, y_tr, y_te, base = split_and_baseline(X, y)

    leakage_scan(df).to_csv("outputs/leakage_scan.csv", index=False)
    leakage_model_comparison(df, X_tr, X_te, y_tr, y_te).to_csv(
        "outputs/leakage_model_comparison.csv", index=False)
    model_comparison(X_tr, y_tr).to_csv("outputs/model_comparison.csv", index=False)

    imb, smote_rows, smote_churners = imbalance(X_tr, X_te, y_tr, y_te)
    imb.to_csv("outputs/imbalance_comparison.csv", index=False)
    base["smote_train_rows"] = smote_rows
    base["smote_train_churners"] = smote_churners
    write_json("outputs/split_and_baseline.json", base)

    table, doubled = threshold_table(X_tr, X_te, y_tr, y_te)
    table.to_csv("outputs/threshold_table.csv", index=False)
    doubled.to_csv("outputs/threshold_table_cost_1000.csv", index=False)
    chosen = choose_threshold(table)
    write_json("outputs/chosen_threshold.json", chosen)

    coefficients(X_tr, y_tr).to_csv("outputs/lr_coefficients.csv", index=False)
    scores, summary = score_everyone(df, X, y, chosen["threshold"])
    scores.to_csv("outputs/churn_scores.csv", index=False)
    write_json("outputs/churn_scores_summary.json", summary)

    for name in ["leakage_scan.csv", "leakage_model_comparison.csv", "model_comparison.csv",
                 "imbalance_comparison.csv", "threshold_table.csv", "threshold_table_cost_1000.csv",
                 "lr_coefficients.csv"]:
        print("---", name)
        print(pd.read_csv("outputs/" + name).to_string(index=False))
    for name in ["split_and_baseline.json", "chosen_threshold.json", "churn_scores_summary.json"]:
        print("---", name)
        print(open("outputs/" + name, encoding="utf-8").read())


if __name__ == "__main__":
    main()