"""
Customer-care pipeline for churn (additive to the existing P3 model).

    python -m src.p3_churn.care_pipeline

1. add plan_type (prepaid / postpaid) and a simulated care-contact log to the 500 customers
2. train a text intent classifier (TF-IDF + logistic regression), score it on held-out messages and on hand-written ones
3. turn the PREDICTED intents into churn features (calls, repeat calls, disputes, cancel / competitor intent, sentiment ...)
4. compare churn models without and with the care features by repeated cross-validation, save the best
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json, warnings
import numpy as np, pandas as pd, joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config.settings import RAW_DIR, PROCESSED_DIR, MODEL_DIR, P3
from src.p3_churn import care_sim as cs

warnings.filterwarnings("ignore")
SIM_END = pd.Timestamp("2024-03-31 00:00:00")
SEED = 42

BASE_CAT = ["contract_type", "payment_method", "internet_service_type"]
BASE_NUM = ["tenure_months", "monthly_charges", "charge_per_tenure_ratio", "tech_support_flag", "paperless_billing_flag",
            "service_call_frequency_30d", "anomaly_count_30d", "wifi_breach_count_30d", "days_since_last_anomaly"]
CARE_CAT = ["plan_type"]
CARE_NUM = cs.CARE_FEATURES

# written by hand, different wording from the templates: the honest check of the intent classifier
HAND = [
    ("There is a payment on my statement that I did not authorise, return it", "billing_dispute"), ("Your company overcharged me again and I want a correction", "billing_dispute"),
    ("I will not accept this bill, the amount is incorrect", "billing_dispute"), ("Could you tell me what the monthly fee covers?", "billing_question"),
    ("when do you collect the money each month", "billing_question"), ("please explain the new item on my statement", "billing_question"),
    ("the whole building has lost its connection since last night", "outage_report"), ("my box shows no signal and nothing works", "outage_report"), ("the line has been dead for hours", "outage_report"),
    ("speeds are far below what was promised in my contract", "slow_speed"), ("everything loads painfully slowly after dinner", "slow_speed"), ("my video meetings stutter because the line is so slow", "slow_speed"),
    ("walk me through installing the new modem", "technical_help"), ("how can I rename my wireless network", "technical_help"), ("I cannot get the set top box to boot, any tips", "technical_help"),
    ("I would like a bigger data package from now on", "plan_change"), ("is there a cheaper option for my usage", "plan_change"), ("I am relocating next month, can you move my line", "plan_change"),
    ("I am terminating my agreement, send me the confirmation", "cancel_service"), ("I no longer want this subscription", "cancel_service"), ("please stop my service at the end of this month", "cancel_service"),
    ("a rival carrier offered half the price, what can you do", "competitor_offer"), ("Vodafone is advertising a much better tariff than mine", "competitor_offer"),
    ("my neighbour switched to O2 and pays far less", "competitor_offer"), ("unless you lower my price I will move to another provider", "competitor_offer"),
]


def _train_intent(rng_seed=7):
    rng = np.random.default_rng(rng_seed)
    texts, labels = [], []
    for it in cs.INTENTS:
        for _ in range(420):
            texts.append(cs.make_text(it, rng, mixed=0.15, typos=0.08)); labels.append(it)
    Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.25, stratify=labels, random_state=1)
    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2), LogisticRegression(C=6, max_iter=800))
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    hx, hy = [h[0] for h in HAND], [h[1] for h in HAND]
    hp = clf.predict(hx)
    # final model uses all generated data
    clf.fit(texts, labels)
    m = {"intents": cs.INTENTS, "n_train": len(Xtr), "n_test": len(Xte),
         "holdout_accuracy": float(accuracy_score(yte, pred)), "holdout_macro_f1": float(f1_score(yte, pred, average="macro")),
         "handwritten_n": len(hx), "handwritten_accuracy": float(accuracy_score(hy, hp)),
         "handwritten_errors": [{"text": t, "true": y, "pred": p} for t, y, p in zip(hx, hy, hp) if y != p],
         "confusion": confusion_matrix(yte, pred, labels=cs.INTENTS).tolist(),
         "per_intent_f1": {i: float(f) for i, f in zip(cs.INTENTS, f1_score(yte, pred, labels=cs.INTENTS, average=None))}}
    return clf, m


def _model(kind):
    if kind == "logreg":
        return LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced")
    if kind == "mlp":
        return MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.05, max_iter=600, early_stopping=True, random_state=0)
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0, random_state=0)


def _pipe(kind, cat, num):
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat), ("num", StandardScaler(), num)])
    return Pipeline([("pre", pre), ("m", _model(kind))])


def _cv_scores(df, kind, cat, num, rep=4, seed=SEED):
    y = df["churn"].values; X = df[cat + num]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=rep, random_state=seed)
    aucs, aps = [], []
    for tr, te in cv.split(X, y):
        p = _pipe(kind, cat, num).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        aucs.append(roc_auc_score(y[te], p)); aps.append(average_precision_score(y[te], p))
    return np.array(aucs), np.array(aps)


def main():
    rng = np.random.default_rng(SEED)
    cust = pd.read_parquet(RAW_DIR / "churn_customers.parquet").reset_index(drop=True)
    cust["plan_type"] = cs.assign_plan_type(cust, rng)
    log = cs.generate_care_log(cust, SIM_END, rng)
    print(f"customers {len(cust)}  contacts {len(log)}  churn rate {cust.churn.mean():.1%}")

    intent_clf, intent_metrics = _train_intent()
    proba = intent_clf.predict_proba(log["text"])
    log["predicted_intent"] = intent_clf.classes_[proba.argmax(1)]
    log["intent_confidence"] = proba.max(1).round(4)
    log["sentiment"] = log["text"].map(cs.sentiment).round(3)
    intent_metrics["on_contact_log_accuracy"] = float((log["predicted_intent"] == log["true_intent"]).mean())
    print("intent: holdout acc %.3f | hand-written acc %.3f | on log %.3f" % (intent_metrics["holdout_accuracy"], intent_metrics["handwritten_accuracy"], intent_metrics["on_contact_log_accuracy"]))

    feats = []
    for cid, g in log.groupby("customer_id"):
        feats.append({"customer_id": cid, **cs.care_features(g, SIM_END)})
    f = pd.DataFrame(feats)
    cust = cust.merge(f, on="customer_id", how="left")
    for c in CARE_NUM:
        cust[c] = cust[c].fillna(90 if c == "days_since_last_contact" else 0)
    print(cust.groupby("churn")[["care_calls_90d", "dispute_count_90d", "cancel_intent_90d"]].mean().round(2).to_string())

    base_cat, base_num = BASE_CAT, BASE_NUM
    care_cat, care_num = BASE_CAT + CARE_CAT, BASE_NUM + CARE_NUM
    res = {}
    for kind in ("logreg", "mlp", "hgb"):
        a0, p0 = _cv_scores(cust, kind, base_cat, base_num)
        a1, p1 = _cv_scores(cust, kind, care_cat, care_num)
        d = a1 - a0
        res[kind] = {"auc_base": float(a0.mean()), "auc_base_sd": float(a0.std()), "auc_care": float(a1.mean()), "auc_care_sd": float(a1.std()),
                     "ap_base": float(p0.mean()), "ap_care": float(p1.mean()), "auc_gain": float(d.mean()), "auc_gain_se": float(d.std() / np.sqrt(len(d))),
                     "folds_better": int((d > 0).sum()), "folds": int(len(d))}
        print(f"{kind:7s} base AUC {a0.mean():.3f}  +care {a1.mean():.3f}  gain {d.mean():+.3f}  better in {(d > 0).sum()}/{len(d)} folds")
    best = max(res, key=lambda k: res[k]["auc_care"])
    print("best model with care features:", best)

    # out-of-fold risk for every customer (honest, never scored by a model that saw that customer)
    X, y = cust[care_cat + care_num], cust["churn"].values
    oof = cross_val_predict(_pipe(best, care_cat, care_num), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y, oof)
    f1s = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-9)
    thr_best = float(thr[int(np.argmax(f1s))])
    pred = oof >= thr_best
    oof_stats = {"roc_auc": float(roc_auc_score(y, oof)), "avg_prec": float(average_precision_score(y, oof)), "threshold": thr_best,
                 "precision": float((pred & (y == 1)).sum() / max(pred.sum(), 1)), "recall": float((pred & (y == 1)).sum() / max((y == 1).sum(), 1)), "f1": float(f1s.max())}
    final = _pipe(best, care_cat, care_num).fit(X, y)
    # permutation importance on out-of-fold quality is expensive; use drop-in permutation on the final model with held-out fold
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=3)
    tmp = _pipe(best, care_cat, care_num).fit(Xtr, ytr)
    base_auc = roc_auc_score(yte, tmp.predict_proba(Xte)[:, 1]); imp = {}
    prng = np.random.default_rng(0)
    for col in care_cat + care_num:
        drops = []
        for _ in range(25):
            Xp = Xte.copy(); Xp[col] = prng.permutation(Xp[col].values)
            drops.append(base_auc - roc_auc_score(yte, tmp.predict_proba(Xp)[:, 1]))
        imp[col] = float(np.mean(drops))
    imp = dict(sorted(imp.items(), key=lambda kv: -kv[1])[:12])

    cust["churn_prob"] = oof.round(4)
    seg = {}
    for plan, g in cust.groupby("plan_type"):
        seg[plan] = {"customers": int(len(g)), "churn_rate": float(g["churn"].mean()), "avg_risk": float(g["churn_prob"].mean()),
                     "avg_calls_90d": float(g["care_calls_90d"].mean()), "dispute_rate": float((g["dispute_count_90d"] > 0).mean()),
                     "cancel_or_competitor_share": float(((g["cancel_intent_90d"] + g["competitor_intent_90d"]) > 0).mean())}
    mix = {}
    for name, flag in (("churners", 1), ("stayers", 0)):
        ids = cust.loc[cust["churn"] == flag, "customer_id"]
        sub = log[log["customer_id"].isin(ids)]
        mix[name] = {i: float((sub["predicted_intent"] == i).mean()) for i in cs.INTENTS}
    care_rel = {c: float(np.corrcoef(cust[c], cust["churn"])[0, 1]) for c in CARE_NUM}

    metrics = {"note": "Simulated care data. The care behaviour is generated to correlate with churn, so the gain is by construction; it shows the pipeline works.",
               "customers": int(len(cust)), "contacts": int(len(log)), "intent": intent_metrics, "cv": res, "best_model": best,
               "features_base": base_cat + base_num, "features_care": care_cat + care_num, "oof": oof_stats, "importance_auc_drop": imp,
               "segments": seg, "intent_mix": mix, "corr_with_churn": care_rel,
               "threshold": thr_best, "high_risk_threshold": min(0.95, thr_best + 0.20)}
    MODEL_DIR.mkdir(exist_ok=True); PROCESSED_DIR.mkdir(exist_ok=True)
    joblib.dump({"pipeline": final, "features_cat": care_cat, "features_num": care_num, "best": best, "threshold": thr_best}, MODEL_DIR / "p3c_churn_model.joblib")
    joblib.dump(intent_clf, MODEL_DIR / "p3c_intent_model.joblib")
    log.to_parquet(PROCESSED_DIR / "p3c_contacts.parquet", index=False)
    cust.to_parquet(PROCESSED_DIR / "p3c_customers.parquet", index=False)
    (MODEL_DIR / "p3c_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("saved. OOF AUC %.3f  threshold %.3f  P %.2f R %.2f" % (oof_stats["roc_auc"], thr_best, oof_stats["precision"], oof_stats["recall"]))
    print("segments:", json.dumps(seg, indent=1))


if __name__ == "__main__":
    main()
