"""
Customer-care simulation for churn prediction.

Everything here is SIMULATED, in the same spirit as the rest of the platform: customers, calls and call text are generated,
the churn label is the one already in data/raw/churn_customers.parquet. Care behaviour is generated to correlate with churn
(churners call more, dispute more, mention cancelling or competitors), which is the realistic direction: care contacts are a
leading indicator. Because the coupling is a modelling choice, the gain reported from adding these features is by construction,
and the UI says so.
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd

INTENTS = ["billing_question", "billing_dispute", "outage_report", "slow_speed",
           "technical_help", "plan_change", "cancel_service", "competitor_offer"]
INTENT_LABEL = {"billing_question": "Billing question", "billing_dispute": "Billing dispute", "outage_report": "Outage report",
                "slow_speed": "Slow speed", "technical_help": "Technical help", "plan_change": "Plan change",
                "cancel_service": "Wants to cancel", "competitor_offer": "Competitor offer"}
CHURN_INTENTS = ("cancel_service", "competitor_offer")
COMPETITORS = ["Vodafone", "O2", "1&1", "Pyur", "a cable provider", "another provider"]
CHANNELS = ["phone", "chat", "app", "email"]

TEMPLATES = {
    "billing_question": [
        "Can you explain the charges on my latest bill?", "Why is my invoice higher this month?", "When will my bill be issued and how do I pay it?",
        "I do not understand the line items on my invoice.", "How can I change the date my payment is taken?", "Where do I find my billing statement?",
        "What is this extra fee on my account?", "Could you send me a copy of last month's invoice please?"],
    "billing_dispute": [
        "I was charged {amount} euros twice and I want that refunded.", "This charge is wrong, I never booked that and I dispute it.",
        "You billed me for a service I cancelled months ago, this is unacceptable.", "I am disputing the {amount} euro charge on my bill.",
        "I was promised a discount and it is missing again, I want a correction of my invoice.", "The late fee is unfair, I paid on time. Please reverse it.",
        "I have already complained about this overcharge and nothing happened, I want my money back.", "My bill is wrong again, I will not pay the extra {amount} euros."],
    "outage_report": [
        "My internet has been down since this morning.", "There is no connection at all, the router light is red.", "The internet keeps dropping every few minutes.",
        "Is there an outage in my area? Nothing works.", "No internet since yesterday evening, please send a technician.", "The connection is gone again, this is the third time this week.",
        "My modem lost sync and will not reconnect.", "Everything is offline here, TV and internet."],
    "slow_speed": [
        "My internet is very slow, much lower than what I pay for.", "Speed test shows {n} megabits but I booked a lot more.", "Video calls are lagging and the wifi is terrible.",
        "Downloads crawl in the evening, can you check my line?", "The wifi signal is weak in the bedroom and speed is poor.", "Streaming keeps buffering, the speed is far too low.",
        "Why is my connection so slow since last week?", "Pages take forever to load, please look at my speed."],
    "technical_help": [
        "How do I set up my new router?", "I need help resetting my wifi password.", "How can I connect my printer to the network?",
        "The router firmware needs an update, how do I do it?", "Can you help me configure the guest network?", "My tv box will not start, what should I do?",
        "How do I pair the repeater with my router?", "I need a technician appointment to install the modem."],
    "plan_change": [
        "I would like to upgrade to a faster tariff.", "Can I switch to a cheaper plan?", "What options do I have to add a mobile bundle?",
        "I am moving to a new flat, how can I transfer my contract?", "Please change my plan to the one with unlimited data.", "Can you tell me about your current offers for existing customers?",
        "I want to move from prepaid to a monthly contract.", "I would like to add a tv package to my plan."],
    "cancel_service": [
        "I want to cancel my contract, how do I do that?", "Please terminate my subscription at the earliest date.", "I am done with this service, cancel everything.",
        "Tell me the notice period, I am leaving.", "I will cancel if this is not fixed this week.", "Close my account please, I have had enough.",
        "How can I end my plan without paying a penalty?", "I am going to switch off my service next month, please confirm the cancellation."],
    "competitor_offer": [
        "{comp} offered me a cheaper deal, can you match it?", "I got an offer from {comp} with double the speed for less money.", "A friend pays much less at {comp}, why am I paying more?",
        "{comp} is calling me every day with a better price, what can you offer?", "I am thinking about switching to {comp} unless you improve my price.",
        "Can you beat the offer I received from {comp}?", "{comp} gives new customers a free router and a lower price, what about loyal customers?", "I compared tariffs and {comp} is better value, convince me to stay."],
}

MORE = {
 "billing_question": ["what is the amount due and by when", "I need an overview of what I paid in the last months", "how is my monthly total calculated", "does the bill include the router rental"],
 "billing_dispute": ["you debited my account twice, give me the money back", "I did not order this add-on and it was charged anyway", "I contest the amount on this invoice, it is incorrect", "an unauthorised payment was taken, please reverse it", "the extra fee on my statement is a mistake and I refuse to pay it"],
 "outage_report": ["no connectivity at home since two days, line is dead", "the line is down and the modem shows no signal", "service interruption again, nothing loads at all", "the router lights are off and I have no internet"],
 "slow_speed": ["my download rate is well below the contracted speed", "the connection crawls every night and video freezes", "wifi barely reaches the upper floor and is very sluggish", "throughput is a fraction of my tariff"],
 "technical_help": ["how do I connect a repeater to the router", "where is the reset button on the modem", "I need an engineer to install the box", "please explain how to change the network name"],
 "plan_change": ["can I get a faster tariff instead", "downgrade me to something cheaper please", "we are relocating, can the line move with us", "switch me to the plan with more data"],
 "cancel_service": ["I want out of this contract, what is the exit process", "end my contract please as of the next possible date", "cancel my line from next month", "I am quitting this service, send me the termination confirmation"],
 "competitor_offer": ["{comp} quoted me ten euro less, will you match it", "I saw an ad from {comp} that is cheaper than what I pay you", "considering a move to another carrier because of price", "{comp} has a better deal for new customers than I get"],
}
for _k,_v in MORE.items():
    TEMPLATES[_k] += _v
FILLERS_PRE = ["Hello, ", "Hi, ", "Good morning, ", "Hey, ", "", "", "", "Excuse me, ", "Hello I have a problem. "]
FILLERS_POST = [" Thanks.", " Please help.", "", "", "", " This is urgent.", " I have been a customer for years.", " Please call me back."]

NEG = {"wrong", "unacceptable", "terrible", "slow", "down", "dropping", "nothing", "never", "again", "enough", "unfair", "angry", "complain", "complained",
       "cancel", "terminate", "leaving", "disputing", "dispute", "refund", "overcharge", "lagging", "poor", "buffering", "offline", "lost", "gone", "crawl", "urgent", "will not", "done"}
POS = {"thanks", "thank", "please", "great", "good", "happy", "love", "perfect", "help"}


def _typo(word: str, rng) -> str:
    if len(word) < 5:
        return word
    i = int(rng.integers(1, len(word) - 2))
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


def make_text(intent: str, rng, mixed: float = 0.12, typos: float = 0.06) -> str:
    t = str(rng.choice(TEMPLATES[intent]))
    t = t.replace("{amount}", str(int(rng.integers(9, 180)))).replace("{n}", str(int(rng.integers(8, 90)))).replace("{comp}", str(rng.choice(COMPETITORS)))
    t = str(rng.choice(FILLERS_PRE)) + t + str(rng.choice(FILLERS_POST))
    if rng.random() < mixed:                         # a second, secondary topic in the same message
        other = str(rng.choice([i for i in INTENTS if i != intent]))
        o = str(rng.choice(TEMPLATES[other])).replace("{amount}", "30").replace("{n}", "20").replace("{comp}", str(rng.choice(COMPETITORS)))
        t = t + " Also, " + o[0].lower() + o[1:]
    words = t.split(" ")
    words = [_typo(w, rng) if rng.random() < typos else w for w in words]
    return " ".join(words)


def sentiment(text: str) -> float:
    """Tiny lexicon score in [-1, 1]. Real deployments would use a trained sentiment model."""
    toks = re.findall(r"[a-z']+", text.lower())
    if not toks:
        return 0.0
    neg = sum(t in NEG for t in toks) + 1.5 * text.lower().count("will not")
    pos = sum(t in POS for t in toks)
    return float(np.clip((pos - 1.4 * neg) / (len(toks) ** 0.5 * 1.4), -1, 1))


# ---------------------------------------------------------------- intent mix by customer type
_BASE_NONCHURN = dict(billing_question=.20, billing_dispute=.05, outage_report=.17, slow_speed=.17, technical_help=.21, plan_change=.15, cancel_service=.02, competitor_offer=.03)
_BASE_CHURN = dict(billing_question=.11, billing_dispute=.17, outage_report=.15, slow_speed=.16, technical_help=.09, plan_change=.08, cancel_service=.14, competitor_offer=.10)


def intent_probs(churner: bool, anomaly_norm: float = 0.0, prepaid: bool = False) -> np.ndarray:
    d = dict(_BASE_CHURN if churner else _BASE_NONCHURN)
    d["outage_report"] *= 1 + 2.0 * anomaly_norm; d["slow_speed"] *= 1 + 1.5 * anomaly_norm
    if prepaid:
        d["billing_dispute"] *= 1.25; d["plan_change"] *= 1.3          # top-up and balance confusion
    p = np.array([d[i] for i in INTENTS], float)
    return p / p.sum()


def assign_plan_type(customers: pd.DataFrame, rng) -> pd.Series:
    """Prepaid vs postpaid. Prepaid is more common on month-to-month and among churners (simulated coupling)."""
    p = np.where(customers["contract_type"].eq("Month-to-month"), np.where(customers["churn"] == 1, 0.45, 0.25), np.where(customers["churn"] == 1, 0.10, 0.04))
    return pd.Series(np.where(rng.random(len(customers)) < p, "Prepaid", "Postpaid"), index=customers.index)


def contact_count_90d(churner: bool, anomaly_norm: float, prepaid: bool, rng) -> int:
    lam = (3.3 if churner else 1.3) * (1 + 0.8 * anomaly_norm) * (0.9 if prepaid else 1.0)
    lam *= rng.gamma(shape=3.0, scale=1 / 3.0)       # customer-to-customer variation, so the groups overlap
    return int(rng.poisson(lam))


def generate_care_log(customers: pd.DataFrame, sim_end: pd.Timestamp, rng) -> pd.DataFrame:
    rows = []
    cid = 0
    for _, c in customers.iterrows():
        churner = bool(c["churn"]); prepaid = c["plan_type"] == "Prepaid"
        anom = float(min(c.get("anomaly_count_30d", 0), 600) / 600)
        n = contact_count_90d(churner, anom, prepaid, rng)
        probs = intent_probs(churner, anom, prepaid)
        t = None
        for k in range(n):
            if t is not None and rng.random() < (0.32 if churner else 0.12):
                ts = t + pd.Timedelta(days=float(rng.uniform(0.2, 5.0)))          # repeat contact soon after the previous one
                if ts > sim_end: ts = sim_end - pd.Timedelta(hours=float(rng.uniform(1, 48)))
            else:
                ts = sim_end - pd.Timedelta(days=float(rng.uniform(0, 90)))
            t = ts
            intent = str(rng.choice(INTENTS, p=probs))
            text = make_text(intent, rng)
            channel = str(rng.choice(CHANNELS, p=[0.55, 0.22, 0.13, 0.10] if churner else [0.45, 0.25, 0.18, 0.12]))
            p_res = (0.62 if churner else 0.88) * (0.7 if intent == "billing_dispute" else 1.0)
            cid += 1
            rows.append({"contact_id": cid, "customer_id": c["customer_id"], "ts": ts, "channel": channel, "true_intent": intent, "text": text,
                         "resolved": int(rng.random() < p_res), "handle_min": round(float(rng.lognormal(1.9 if churner else 1.6, 0.45)), 1),
                         "dispute_amount": float(int(rng.integers(9, 180))) if intent == "billing_dispute" else 0.0})
    df = pd.DataFrame(rows).sort_values("ts").reset_index(drop=True)
    return df


# ---------------------------------------------------------------- features from a contact list
CARE_FEATURES = ["care_calls_30d", "care_calls_90d", "repeat_contacts_7d", "dispute_count_90d", "open_disputes",
                 "cancel_intent_90d", "competitor_intent_90d", "negative_sentiment_share", "unresolved_share_90d", "days_since_last_contact"]


def care_features(contacts: pd.DataFrame, as_of: pd.Timestamp) -> dict:
    """contacts: one customer's rows with predicted_intent, sentiment, resolved, ts. Window = 90 days before as_of."""
    c = contacts[(contacts["ts"] <= as_of) & (contacts["ts"] > as_of - pd.Timedelta(days=90))].sort_values("ts")
    n90 = len(c)
    if n90 == 0:
        return dict(care_calls_30d=0, care_calls_90d=0, repeat_contacts_7d=0, dispute_count_90d=0, open_disputes=0, cancel_intent_90d=0,
                    competitor_intent_90d=0, negative_sentiment_share=0.0, unresolved_share_90d=0.0, days_since_last_contact=90)
    n30 = int((c["ts"] > as_of - pd.Timedelta(days=30)).sum())
    gaps = c["ts"].diff().dt.total_seconds().div(86400)
    disputes = c["predicted_intent"] == "billing_dispute"
    open_d = int((disputes & (c["resolved"] == 0) & (c["ts"] > as_of - pd.Timedelta(days=60))).sum())
    return dict(care_calls_30d=n30, care_calls_90d=n90, repeat_contacts_7d=int((gaps <= 7).sum()), dispute_count_90d=int(disputes.sum()),
                open_disputes=open_d, cancel_intent_90d=int((c["predicted_intent"] == "cancel_service").sum()),
                competitor_intent_90d=int((c["predicted_intent"] == "competitor_offer").sum()),
                negative_sentiment_share=float((c["sentiment"] < -0.15).mean()), unresolved_share_90d=float((c["resolved"] == 0).mean()),
                days_since_last_contact=int(max(0, (as_of - c["ts"].iloc[-1]).total_seconds() // 86400)))
