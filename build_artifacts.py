"""One-shot build: SQLite DB, FAISS knowledge index, NLP models and fraud model.

Usage:  python build_artifacts.py
"""
import json

from bank_ai.classifiers import train_fraud_model, train_intent_and_risk_models
from bank_ai.config import METRICS_PATH
from bank_ai.database import load_raw_data_into_db
from bank_ai.retriever import build_faiss_index


def main() -> None:
    print("1/4 Loading CSVs into SQLite ...")
    load_raw_data_into_db()
    print("2/4 Building FAISS knowledge index ...")
    print(f"    indexed {build_faiss_index()} documents")
    print("3/4 Training intent + risk classifiers ...")
    text_metrics = train_intent_and_risk_models()
    print("4/4 Training transaction fraud model ...")
    fraud_metrics = train_fraud_model()

    metrics = {"intent": text_metrics["intent"], "query_risk": text_metrics["risk_level"],
               "fraud_model": fraud_metrics}
    existing = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    existing.update(metrics)
    METRICS_PATH.write_text(json.dumps(existing, indent=2))
    for name, values in metrics.items():
        summary = {k: v for k, v in values.items() if not k.endswith("report")}
        print(f"  {name}: {summary}")


if __name__ == "__main__":
    main()
