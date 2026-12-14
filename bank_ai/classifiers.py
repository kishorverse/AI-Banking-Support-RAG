"""NLP layer (intent, sentiment), query risk classification and transaction fraud model."""
import json
import re

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from bank_ai.config import (FRAUD_MODEL_PATH, INTENT_LABEL_MAP, INTENT_MODEL_PATH,
                            QA_PAIRS_JSON, RISK_MODEL_PATH, RISK_ORDER, TICKETS_CSV,
                            TRANSACTIONS_CSV)
from bank_ai.retriever import embed_texts

GENERAL_INTENT_THRESHOLD = 0.40  # below this confidence the query is treated as "General"

# ----------------------------------------------------------------------------- helpers

AMOUNT_PATTERN = re.compile(
    r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)\s*(lakh|lac|l|k|crore|cr)?", re.IGNORECASE)
UNIT_MULTIPLIER = {"k": 1e3, "lakh": 1e5, "lac": 1e5, "l": 1e5, "crore": 1e7, "cr": 1e7}


def extract_amount(text: str) -> float | None:
    """Largest rupee amount mentioned in the text (₹10,000 / Rs 2 lakh / INR 5k)."""
    amounts = []
    for number, unit in AMOUNT_PATTERN.findall(text):
        try:
            value = float(number.replace(",", ""))
        except ValueError:
            continue
        amounts.append(value * UNIT_MULTIPLIER.get(unit.lower(), 1))
    return max(amounts) if amounts else None


def load_ticket_training_data() -> pd.DataFrame:
    tickets = pd.read_csv(TICKETS_CSV)
    tickets["intent"] = tickets.category.replace(INTENT_LABEL_MAP)
    return tickets


def load_qa_pairs() -> list[dict]:
    return json.loads(QA_PAIRS_JSON.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- sentiment

SENTIMENT_LEXICON = {
    "Angry": ["angry", "ridiculous", "worst", "pathetic", "unacceptable", "furious",
              "fed up", "useless", "disgusting", "cheated", "!!"],
    "Frustrated": ["still", "again", "already", "multiple times", "no response", "not resolved",
                   "keeps", "even though", "twice", "weeks", "nobody", "pending"],
    "Urgent": ["urgent", "immediately", "asap", "right now", "emergency", "quickly",
               "didn't make", "did not make", "unauthorized", "hacked", "stolen", "fraud",
               "never requested", "without my"],
    "Anxious": ["worried", "scared", "afraid", "is my account safe", "concerned", "panic",
                "nervous", "help me", "lost my job"],
    "Confused": ["why", "how do", "how long", "what is", "don't understand", "confused",
                 "not sure", "which"],
}
SENTIMENT_PRIORITY = ["Angry", "Urgent", "Frustrated", "Anxious", "Confused"]


def analyze_sentiment(text: str) -> dict:
    """Lexicon-based emotion + urgency detection.

    The ticket `sentiment` column is statistically independent of the query text
    (see evaluate.py), so a supervised model cannot learn it; rules are used instead.
    """
    lowered = text.lower()
    scores = {label: sum(lowered.count(term) for term in terms)
              for label, terms in SENTIMENT_LEXICON.items()}
    label = max(SENTIMENT_PRIORITY, key=lambda l: (scores[l], -SENTIMENT_PRIORITY.index(l)))
    if scores[label] == 0:
        label = "Neutral"
    urgency = min(1.0, 0.35 * scores["Urgent"] + 0.3 * scores["Angry"]
                  + 0.2 * scores["Frustrated"] + 0.15 * scores["Anxious"])
    return {"label": label, "urgency_score": round(urgency, 2), "scores": scores}


# ----------------------------------------------------------------------------- intent & risk

def _make_text_classifier() -> LogisticRegression:
    return LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced")


def train_intent_and_risk_models() -> dict:
    """Train embedding+LogReg classifiers for intent and risk; return evaluation metrics.

    Tickets are generated from 40 query templates, so a random split would leak
    near-duplicates. GroupKFold by template measures generalisation to unseen
    phrasings, and the 20 hand-written QA questions act as an external test set.
    """
    tickets = load_ticket_training_data()
    qa_pairs = load_qa_pairs()
    ticket_vectors = embed_texts(tickets.query_text.tolist())
    template_groups = tickets.sub_category

    metrics = {}
    for target, path in [("intent", INTENT_MODEL_PATH), ("risk_level", RISK_MODEL_PATH)]:
        labels = tickets[target]
        cv_pred = cross_val_predict(_make_text_classifier(), ticket_vectors, labels,
                                    groups=template_groups, cv=GroupKFold(n_splits=5))
        model = _make_text_classifier().fit(ticket_vectors, labels)
        joblib.dump(model, path)

        qa_pred = model.predict(embed_texts([q["question"] for q in qa_pairs]))
        qa_true = [q["category"] if target == "intent" else q["risk_level"] for q in qa_pairs]
        metrics[target] = {
            "grouped_cv_accuracy": round(accuracy_score(labels, cv_pred), 3),
            "grouped_cv_macro_f1": round(f1_score(labels, cv_pred, average="macro"), 3),
            "qa_holdout_accuracy": round(accuracy_score(qa_true, qa_pred), 3),
            "qa_holdout_report": classification_report(qa_true, qa_pred, output_dict=True,
                                                       zero_division=0),
        }
    return metrics


HIGH_RISK_KEYWORDS = ["otp", "sim swap", "phishing", "cvv", "hacked", "account takeover",
                      "multiple", "didn't make", "did not make", "unauthorized",
                      "without my", "stolen", "pin"]


def rule_based_risk(text: str, intent: str) -> tuple[str, list[str]]:
    """Risk rules taken from Fraud Handling Policy §5 (amount bands and red flags)."""
    lowered = text.lower()
    reasons = []
    level = "Low"
    amount = extract_amount(text)
    if amount is not None and amount > 50_000:
        level = "High"
        reasons.append(f"Amount ₹{amount:,.0f} > ₹50,000 (Policy §5)")
    elif amount is not None and amount >= 10_000 and intent == "Fraud":
        level = "Medium"
        reasons.append(f"Disputed amount ₹{amount:,.0f} in ₹10k–50k band (Policy §5)")
    hits = [k for k in HIGH_RISK_KEYWORDS if k in lowered]
    if intent == "Fraud" and hits:
        level = "High"
        reasons.append(f"Fraud red flags: {', '.join(hits)}")
    return level, reasons


class QueryClassifier:
    """Loads trained models once and classifies a customer query."""

    def __init__(self):
        self.intent_model = joblib.load(INTENT_MODEL_PATH)
        self.risk_model = joblib.load(RISK_MODEL_PATH)

    def classify(self, text: str) -> dict:
        vector = embed_texts([text])
        intent_probs = dict(zip(self.intent_model.classes_,
                                self.intent_model.predict_proba(vector)[0].round(3)))
        intent = max(intent_probs, key=intent_probs.get)
        if intent_probs[intent] < GENERAL_INTENT_THRESHOLD:
            intent = "General"

        ml_risk = self.risk_model.predict(vector)[0]
        rule_risk, reasons = rule_based_risk(text, intent)
        final_risk = max(ml_risk, rule_risk, key=RISK_ORDER.get)
        reasons.insert(0, f"ML risk model: {ml_risk}")
        return {
            "intent": intent,
            "intent_confidence": float(max(intent_probs.values())),
            "intent_probabilities": {k: float(v) for k, v in intent_probs.items()},
            "risk_level": final_risk,
            "risk_reasons": reasons,
            "amount_detected": extract_amount(text),
            "sentiment": analyze_sentiment(text),
        }


# ----------------------------------------------------------------------------- fraud model

FRAUD_NUMERIC = ["amount_inr", "hour_of_day", "is_international", "velocity_flag",
                 "geo_anomaly_flag", "high_amount_flag"]
FRAUD_CATEGORICAL = ["transaction_type", "merchant_category", "city", "day_of_week"]


def prepare_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Convert Yes/No flags to 0/1 and keep only model columns."""
    out = df[FRAUD_NUMERIC + FRAUD_CATEGORICAL].copy()
    for col in ["is_international", "velocity_flag", "geo_anomaly_flag", "high_amount_flag"]:
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].eq("Yes").astype(int)
    return out


def train_fraud_model() -> dict:
    """RandomForest on the transaction dataset; returns held-out metrics."""
    txns = pd.read_csv(TRANSACTIONS_CSV)
    features, labels = prepare_transaction_features(txns), txns.fraud_label
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.25, stratify=labels, random_state=42)

    model = Pipeline([
        ("encode", ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore"), FRAUD_CATEGORICAL)],
            remainder="passthrough")),
        ("forest", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                          min_samples_leaf=2, random_state=42)),
    ]).fit(x_train, y_train)

    proba = model.predict_proba(x_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    importances = model.named_steps["forest"].feature_importances_
    names = model.named_steps["encode"].get_feature_names_out()
    top_features = sorted(zip(names, importances), key=lambda p: -p[1])[:8]

    model.fit(features, labels)  # final model uses all data
    joblib.dump(model, FRAUD_MODEL_PATH)
    return {
        "test_accuracy": round(accuracy_score(y_test, pred), 3),
        "test_precision": round(precision_score(y_test, pred), 3),
        "test_recall": round(recall_score(y_test, pred), 3),
        "test_f1": round(f1_score(y_test, pred), 3),
        "test_roc_auc": round(roc_auc_score(y_test, proba), 3),
        "top_features": [(n.split("__")[-1], round(float(v), 3)) for n, v in top_features],
    }


def score_transaction(model, transaction: dict) -> float:
    """Fraud probability for one transaction dict (Yes/No or 0/1 flags accepted)."""
    frame = prepare_transaction_features(pd.DataFrame([transaction]))
    return float(model.predict_proba(frame)[0, 1])


def risk_band_from_probability(probability: float) -> str:
    return "High" if probability >= 0.7 else "Medium" if probability >= 0.3 else "Low"
