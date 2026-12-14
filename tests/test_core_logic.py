"""Fast checks for the rule-based logic (no model loading). Run: python -m pytest tests"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bank_ai.classifiers import analyze_sentiment, extract_amount, rule_based_risk  # noqa: E402
from bank_ai.config import POLICY_FILES  # noqa: E402
from bank_ai.pipeline import suggest_actions  # noqa: E402
from bank_ai.retriever import chunk_policy  # noqa: E402


def test_extract_amount_formats():
    assert extract_amount("I see a transaction of ₹10,000 I didn't make") == 10_000
    assert extract_amount("Rs 2 lakh was debited") == 200_000
    assert extract_amount("INR 5k and ₹999") == 5_000
    assert extract_amount("no money mentioned") is None


def test_rule_based_risk_follows_policy_bands():
    assert rule_based_risk("Someone took ₹75,000", "Fraud")[0] == "High"
    assert rule_based_risk("charge of ₹20,000 from a shop", "Fraud")[0] == "Medium"
    assert rule_based_risk("I received an OTP I never requested", "Fraud")[0] == "High"
    assert rule_based_risk("What is the loan interest rate?", "Loan")[0] == "Low"


def test_sentiment_detection():
    assert analyze_sentiment("This is ridiculous, worst bank ever!!")["label"] == "Angry"
    assert analyze_sentiment("Unauthorized debit, please block it immediately")["label"] == "Urgent"
    assert analyze_sentiment("Please update my address")["label"] == "Neutral"


def test_policy_chunking_covers_every_section():
    for path in POLICY_FILES:
        chunks = chunk_policy(path)
        assert chunks, path
        assert [c["section"] for c in chunks] == [str(i) for i in range(1, len(chunks) + 1)]


def test_actions_for_high_risk_fraud_include_card_block():
    actions = suggest_actions("Fraud", "High", [])
    assert any("Block card" in a for a in actions)
    assert suggest_actions("Unknown", "Low", []) == ["Route to a human support agent"]


def test_clean_llm_text_strips_letter_format():
    from bank_ai.generator import clean_llm_text
    raw = ("Dear [Customer],\n\nWe will block your card. See our FAQs at [FAQ link].\n\n"
           "Best regards,\n\n[Your Name]\nCustomer Support Team")
    assert clean_llm_text(raw) == "We will block your card. See our FAQs."
