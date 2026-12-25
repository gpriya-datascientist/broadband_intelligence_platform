"""
Customer-care router (additive). Live, SQLite-backed contact stream + intent classification + churn re-scoring.
Mounted from api/main.py:   from api.care import router as care_router, start_care_live ; app.include_router(care_router)
All data is SIMULATED (see src/p3_churn/care_sim.py).
"""
import json, sqlite3, threading, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from config.settings import MODEL_DIR, PROCESSED_DIR
from src.p3_churn import care_sim as cs

router = APIRouter(prefix="/api/care", tags=["care"])
DB = Path(MODEL_DIR).parent / "care_live.db"
SIM_END = pd.Timestamp("2024-03-31 00:00:00")
SPEED = 3600.0           # 1 real second = 1 simulated hour
TICK = 2.0               # a new contact about every 2 s
_lock = threading.Lock()
S: dict = {}


def _load():
    if S:
        return
    S["intent"] = joblib.load(Path(MODEL_DIR) / "p3c_intent_model.joblib")
    m = joblib.load(Path(MODEL_DIR) / "p3c_churn_model.joblib")
    S["churn"], S["cols"], S["thr"] = m["pipeline"], m["features_cat"] + m["features_num"], float(m["threshold"])
    S["metrics"] = json.loads((Path(MODEL_DIR) / "p3c_metrics.json").read_text())
    S["cust"] = pd.read_parquet(Path(PROCESSED_DIR) / "p3c_customers.parquet").set_index("customer_id", drop=False)
    S["start_real"] = time.time()
    _init_db()


def _db():
    c = sqlite3.connect(DB, timeout=10); c.row_factory = sqlite3.Row
    return c


def _init_db():
    DB.parent.mkdir(exist_ok=True)
    with _db() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS contacts(contact_id INTEGER PRIMARY KEY, customer_id TEXT, ts TEXT, channel TEXT, text TEXT,
                     predicted_intent TEXT, confidence REAL, sentiment REAL, resolved INTEGER, live INTEGER, risk_before REAL, risk_after REAL)""")
        c.execute("CREATE INDEX IF NOT EXISTS ix_cust ON contacts(customer_id, ts)")
        n = c.execute("SELECT COUNT(*) FROM contacts").fetchone()[0]
        if n == 0:   # seed with the 90-day history made by the pipeline
            log = pd.read_parquet(Path(PROCESSED_DIR) / "p3c_contacts.parquet")
            rows = [(int(r.contact_id), r.customer_id, r.ts.isoformat(), r.channel, r.text, r.predicted_intent, float(r.intent_confidence),
                     float(r.sentiment), int(r.resolved), 0, None, None) for r in log.itertuples()]
            c.executemany("INSERT INTO contacts VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)


def sim_now() -> pd.Timestamp:
    return SIM_END + pd.Timedelta(seconds=(time.time() - S["start_real"]) * SPEED)


def _contacts(cid: str) -> pd.DataFrame:
    with _db() as c:
        df = pd.read_sql_query("SELECT * FROM contacts WHERE customer_id=? ORDER BY ts", c, params=(cid,))
    df["ts"] = pd.to_datetime(df["ts"])
    return df


def score(cid: str, as_of: pd.Timestamp, extra: pd.DataFrame | None = None) -> tuple[float, dict]:
    df = _contacts(cid)
    if extra is not None:
        df = pd.concat([df, extra], ignore_index=True)
    f = cs.care_features(df, as_of)
    row = S["cust"].loc[cid].to_dict(); row.update(f)
    X = pd.DataFrame([{k: row[k] for k in S["cols"]}])
    return float(S["churn"].predict_proba(X)[0, 1]), f


def _classify(text: str):
    p = S["intent"].predict_proba([text])[0]; k = int(p.argmax())
    return str(S["intent"].classes_[k]), float(p[k]), cs.sentiment(text), {str(c): float(v) for c, v in zip(S["intent"].classes_, p)}


def _tier(r: float) -> str:
    return "high" if r >= S["metrics"]["high_risk_threshold"] else "elevated" if r >= S["thr"] * 0.6 else "low"


def _new_contact(rng):
    """Pick a customer (churners slightly more likely to call), pick an intent for that customer, write a message."""
    cust = S["cust"]
    w = np.where(cust["churn"] == 1, 2.6, 1.0) * (1 + cust["care_calls_90d"].values * 0.1)
    cid = str(rng.choice(cust["customer_id"].values, p=w / w.sum()))
    c = cust.loc[cid]
    probs = cs.intent_probs(bool(c["churn"]), min(float(c.get("anomaly_count_30d", 0)), 600) / 600, c["plan_type"] == "Prepaid")
    intent = str(rng.choice(cs.INTENTS, p=probs))
    text = cs.make_text(intent, rng)
    return cid, text, str(rng.choice(cs.CHANNELS, p=[0.5, 0.23, 0.17, 0.10])), int(rng.random() < (0.62 if c["churn"] else 0.88))


def ingest(cid: str, text: str, channel: str, resolved: int, live: int = 1) -> dict:
    with _lock:
        ts = sim_now()
        intent, conf, sent, _ = _classify(text)
        before, _f = score(cid, ts)
        new = pd.DataFrame([{"ts": ts, "predicted_intent": intent, "sentiment": sent, "resolved": resolved}])
        after, f = score(cid, ts, new)
        with _db() as c:
            cur = c.execute("INSERT INTO contacts(customer_id,ts,channel,text,predicted_intent,confidence,sentiment,resolved,live,risk_before,risk_after) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                            (cid, ts.isoformat(), channel, text, intent, conf, sent, resolved, live, before, after))
        return {"contact_id": cur.lastrowid, "customer_id": cid, "ts": ts.isoformat(), "channel": channel, "text": text, "intent": intent,
                "confidence": round(conf, 3), "sentiment": round(sent, 2), "resolved": resolved, "risk_before": round(before, 3), "risk_after": round(after, 3),
                "tier": _tier(after), "plan_type": S["cust"].loc[cid]["plan_type"]}


def _loop():
    rng = np.random.default_rng(int(time.time()))
    while True:
        try:
            cid, text, ch, res = _new_contact(rng)
            ingest(cid, text, ch, res)
        except Exception as e:   # keep the stream alive
            print("care live error:", e)
        time.sleep(TICK)


def start_care_live():
    try:
        _load()
    except Exception as e:
        print("care module not loaded (run: python -m src.p3_churn.care_pipeline):", e); return
    threading.Thread(target=_loop, daemon=True, name="care-live").start()


def _need():
    try:
        _load()
    except Exception as e:
        raise HTTPException(503, f"care models not found, run python -m src.p3_churn.care_pipeline ({e})")


@router.get("/summary")
def summary():
    _need()
    now = sim_now(); m = S["metrics"]
    with _db() as c:
        df = pd.read_sql_query("SELECT customer_id, ts, predicted_intent, resolved, live, risk_after FROM contacts", c)
    df["ts"] = pd.to_datetime(df["ts"])
    d30 = df[df["ts"] > now - pd.Timedelta(days=30)]
    live = df[df["live"] == 1]
    # live risk per customer: latest scored contact, else the out-of-fold model risk
    risk = S["cust"]["churn_prob"].copy()
    last = live.sort_values("ts").groupby("customer_id")["risk_after"].last()
    risk.loc[last.index] = last
    tiers = risk.map(_tier).value_counts().to_dict()
    cust = S["cust"].assign(risk=risk)
    seg = {p: {"customers": int(len(g)), "avg_risk": float(g["risk"].mean()), "churn_rate": float(g["churn"].mean()),
               "avg_calls_90d": float(g["care_calls_90d"].mean()), "dispute_rate": float((g["dispute_count_90d"] > 0).mean())} for p, g in cust.groupby("plan_type")}
    top = cust.sort_values("risk", ascending=False).head(8)
    return {"sim_time": now.isoformat(), "contacts_total": int(len(df)), "contacts_live": int(len(live)), "contacts_30d": int(len(d30)),
            "disputes_30d": int((d30["predicted_intent"] == "billing_dispute").sum()), "open_disputes_now": int(((d30["predicted_intent"] == "billing_dispute") & (d30["resolved"] == 0)).sum()),
            "churn_intent_30d": int(d30["predicted_intent"].isin(cs.CHURN_INTENTS).sum()), "repeat_callers": int((d30.groupby("customer_id").size() >= 3).sum()),
            "tiers": {k: int(tiers.get(k, 0)) for k in ("high", "elevated", "low")}, "segments": seg, "high_risk": [
                {"customer_id": r.customer_id, "risk": round(float(r.risk), 3), "plan_type": r.plan_type, "calls_90d": int(r.care_calls_90d)} for r in top.itertuples()],
            "model": {"best": m["best_model"], "auc_base": m["cv"][m["best_model"]]["auc_base"], "auc_care": m["cv"][m["best_model"]]["auc_care"],
                      "intent_acc": m["intent"]["holdout_accuracy"], "hand_acc": m["intent"]["handwritten_accuracy"]}}


@router.get("/feed")
def feed(limit: int = 25, since_id: int = 0):
    _need()
    with _db() as c:
        rows = c.execute("SELECT * FROM contacts WHERE live=1 AND contact_id>? ORDER BY contact_id DESC LIMIT ?", (since_id, limit)).fetchall()
    out = []
    for r in rows:
        out.append({"contact_id": r["contact_id"], "customer_id": r["customer_id"], "ts": r["ts"], "channel": r["channel"], "text": r["text"], "intent": r["predicted_intent"],
                    "confidence": round(r["confidence"], 3), "sentiment": round(r["sentiment"], 2), "resolved": r["resolved"], "risk_before": r["risk_before"], "risk_after": r["risk_after"],
                    "tier": _tier(r["risk_after"]), "plan_type": S["cust"].loc[r["customer_id"]]["plan_type"]})
    return out


@router.get("/intents")
def intents():
    _need()
    m = S["metrics"]
    with _db() as c:
        df = pd.read_sql_query("SELECT predicted_intent AS i, COUNT(*) n FROM contacts GROUP BY i", c)
    return {"labels": cs.INTENT_LABEL, "counts": dict(zip(df["i"], df["n"].astype(int))), "mix": m["intent_mix"], "classifier": m["intent"],
            "cv": m["cv"], "best": m["best_model"], "importance": m["importance_auc_drop"], "corr": m["corr_with_churn"], "oof": m["oof"], "note": m["note"]}


class ClassifyIn(BaseModel):
    text: str
    customer_id: str | None = None


@router.post("/classify")
def classify(b: ClassifyIn):
    _need()
    if not b.text.strip():
        raise HTTPException(400, "empty text")
    intent, conf, sent, probs = _classify(b.text)
    out = {"intent": intent, "label": cs.INTENT_LABEL[intent], "confidence": round(conf, 3), "sentiment": round(sent, 2), "probs": probs}
    cid = b.customer_id or "" 
    if cid and cid in S["cust"].index:
        ts = sim_now()
        before, _ = score(cid, ts)
        after, f = score(cid, ts, pd.DataFrame([{"ts": ts, "predicted_intent": intent, "sentiment": sent, "resolved": 0}]))
        out.update({"customer_id": cid, "risk_before": round(before, 3), "risk_after": round(after, 3), "tier": _tier(after), "what_if": True})
    return out


@router.get("/customer/{cid}")
def customer(cid: str):
    _need()
    if cid not in S["cust"].index:
        raise HTTPException(404, "unknown customer")
    df = _contacts(cid)
    ts = sim_now(); risk, f = score(cid, ts); c = S["cust"].loc[cid]
    tl = df.tail(30).sort_values("ts", ascending=False)
    return {"customer_id": cid, "plan_type": c["plan_type"], "contract_type": c["contract_type"], "tenure_months": float(c["tenure_months"]), "monthly_charges": float(c["monthly_charges"]),
            "risk": round(risk, 3), "tier": _tier(risk), "features": f,
            "timeline": [{"ts": str(r.ts), "intent": r.predicted_intent, "channel": r.channel, "text": r.text, "sentiment": round(float(r.sentiment), 2), "resolved": int(r.resolved),
                          "risk_after": None if pd.isna(r.risk_after) else round(float(r.risk_after), 3)} for r in tl.itertuples()]}


@router.get("/customers")
def customers(limit: int = 12):
    _need()
    return [{"customer_id": r.customer_id, "plan_type": r.plan_type, "calls": int(r.care_calls_90d)} for r in S["cust"].sort_values("care_calls_90d", ascending=False).head(limit).itertuples()]
