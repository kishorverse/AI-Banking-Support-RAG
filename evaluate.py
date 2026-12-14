"""Evaluation: retrieval relevance, response accuracy, sentiment-label check, fraud ablation.

Usage:  python evaluate.py          (run build_artifacts.py first)
"""
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from bank_ai.classifiers import FRAUD_CATEGORICAL
from bank_ai.config import METRICS_PATH, QA_PAIRS_JSON, TICKETS_CSV, TRANSACTIONS_CSV
from bank_ai.pipeline import BankingSupportPipeline
from bank_ai.retriever import embed_texts

POLICY_NAME_TO_DOC = {"Fraud Handling Policy": "fraud_handling_policy",
                      "KYC Policy": "kyc_policy",
                      "Loan Processing Policy": "loan_processing_policy"}
TOP_K = 3


def expected_policy(policy_ref: str) -> tuple[str | None, set[str]]:
    """Map a QA `policy_ref` such as 'Fraud Handling Policy §3, §4' to (doc_id, sections)."""
    for name, doc_id in POLICY_NAME_TO_DOC.items():
        if policy_ref.startswith(name):
            sections = {s.split(".")[0] for s in re.findall(r"§(\d+(?:\.\d+)?)", policy_ref)}
            return doc_id, sections
    return None, set()


def evaluate_rag(pipeline: BankingSupportPipeline, qa_pairs: list[dict],
                 use_llm: bool = False) -> dict:
    """Leave-one-out over the QA set: the QA pair itself is hidden from retrieval."""
    doc_hits, section_hits, reciprocal_ranks, top_scores = [], [], [], []
    category_precision, response_sims, rows = [], [], []

    for qa in qa_pairs:
        result = pipeline.run(qa["question"], use_llm=use_llm, exclude_ids={qa["id"]})
        policies, tickets = result["context"]["policies"], result["context"]["tickets"]
        top_scores.append(policies[0]["score"])
        category_precision.append(np.mean([t["category"] == qa["category"] for t in tickets]))

        doc_id, sections = expected_policy(qa["policy_ref"])
        if doc_id:
            ranks = [i for i, p in enumerate(policies[:TOP_K], 1) if p["doc_id"] == doc_id]
            doc_hits.append(bool(ranks))
            reciprocal_ranks.append(1 / ranks[0] if ranks else 0.0)
            if sections:
                section_hits.append(any(p["doc_id"] == doc_id and p["section"] in sections
                                        for p in policies[:TOP_K]))

        ref_vec, gen_vec = embed_texts([qa["answer"], result["response"]])
        response_sims.append(float(ref_vec @ gen_vec))
        rows.append({"id": qa["id"], "intent_ok": result["intent"] == qa["category"],
                     "risk_ok": result["risk_level"] == qa["risk_level"],
                     "top_policy": policies[0]["title"], "answer_similarity": response_sims[-1]})

    sims = np.array(response_sims)
    return {
        "retrieval": {
            "policy_doc_hit_at_3": round(float(np.mean(doc_hits)), 3),
            "policy_section_hit_at_3": round(float(np.mean(section_hits)), 3),
            "policy_mrr": round(float(np.mean(reciprocal_ranks)), 3),
            "similar_ticket_category_precision_at_3": round(float(np.mean(category_precision)), 3),
            "mean_top1_cosine_score": round(float(np.mean(top_scores)), 3),
            "evaluated_queries": len(qa_pairs),
        },
        "response": {
            "mean_semantic_similarity_to_reference": round(float(sims.mean()), 3),
            "share_similarity_ge_0.7": round(float((sims >= 0.7).mean()), 3),
            "end_to_end_intent_accuracy": round(float(np.mean([r["intent_ok"] for r in rows])), 3),
            "end_to_end_risk_accuracy": round(float(np.mean([r["risk_ok"] for r in rows])), 3),
        },
        "per_query": rows,
    }


def sentiment_label_check() -> dict:
    """Chi-square test: is the ticket sentiment label related to the query template at all?"""
    tickets = pd.read_csv(TICKETS_CSV)
    chi2, p_value, _, _ = chi2_contingency(pd.crosstab(tickets.sub_category, tickets.sentiment))
    return {"chi2_p_value_template_vs_sentiment": round(float(p_value), 3),
            "interpretation": "p > 0.05 -> label is independent of text; lexicon model used"}


def fraud_ablation() -> dict:
    """ROC-AUC of a model that sees only behavioural fields (no pre-computed flags)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    txns = pd.read_csv(TRANSACTIONS_CSV)
    features = txns[["amount_inr", "hour_of_day", *FRAUD_CATEGORICAL]]
    x_train, x_test, y_train, y_test = train_test_split(
        features, txns.fraud_label, test_size=0.25, stratify=txns.fraud_label, random_state=42)
    model = Pipeline([
        ("encode", ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore"), FRAUD_CATEGORICAL)],
            remainder="passthrough")),
        ("forest", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                          random_state=42)),
    ]).fit(x_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(x_test)[:, 1])
    return {"roc_auc_without_flag_columns": round(float(auc), 3),
            "note": "Synthetic data is trivially separable: even without flag columns, "
                    "merchant category / city (e.g. anonymous VPN, foreign city) reveal fraud."}


def main() -> None:
    qa_pairs = json.loads(QA_PAIRS_JSON.read_text(encoding="utf-8"))
    pipeline = BankingSupportPipeline()
    rag_metrics = evaluate_rag(pipeline, qa_pairs)
    rag_metrics["response_llm"] = evaluate_rag(pipeline, qa_pairs, use_llm=True)["response"]
    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    metrics.update({"rag": rag_metrics, "sentiment_label_check": sentiment_label_check(),
                    "fraud_ablation": fraud_ablation()})
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    print(json.dumps({k: v for k, v in rag_metrics.items() if k != "per_query"}, indent=2))
    print(pd.DataFrame(rag_metrics["per_query"]).to_string(index=False))
    print(json.dumps(metrics["sentiment_label_check"], indent=2))
    print(json.dumps(metrics["fraud_ablation"], indent=2))


if __name__ == "__main__":
    main()
