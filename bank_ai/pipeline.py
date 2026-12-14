"""End-to-end pipeline: query -> NLP -> retrieval -> risk -> actions -> response."""
from bank_ai.classifiers import QueryClassifier
from bank_ai.generator import generate_response
from bank_ai.retriever import KnowledgeRetriever, get_encoder

ACTION_PLAYBOOK = {
    ("Fraud", "High"): ["Block card / freeze affected channel immediately",
                        "Raise dispute and share reference number",
                        "Escalate to Fraud Investigation team",
                        "Initiate provisional credit review (10 working days)"],
    ("Fraud", "Medium"): ["Verify recent transactions with the customer",
                          "Raise dispute / chargeback request",
                          "Senior agent review within 4 hours"],
    ("Fraud", "Low"): ["Verify transaction details with the customer",
                       "Check merchant / subscription records"],
    ("KYC", None): ["Request KYC documents (Aadhaar / PAN / OVD)",
                    "Share V-CIP / branch verification options"],
    ("Loan", None): ["Share application status and expected timeline",
                     "Request any pending loan documents"],
    ("Account Access", None): ["Verify identity and reset credentials securely",
                               "Check account status / restrictions"],
    ("General", None): ["Route to a human support agent"],
}


def suggest_actions(intent: str, risk_level: str, faqs: list[dict]) -> list[str]:
    """Playbook actions for intent+risk, plus the closest FAQ's recommended action."""
    actions = list(ACTION_PLAYBOOK.get((intent, risk_level))
                   or ACTION_PLAYBOOK.get((intent, None), ACTION_PLAYBOOK[("General", None)]))
    if risk_level == "High" and intent != "Fraud":
        actions.append("Escalate ticket to senior agent (High risk)")
    if faqs and faqs[0]["score"] >= 0.6:
        faq_action = f"FAQ guidance: {faqs[0]['suggested_action']}"
        if faq_action not in actions:
            actions.append(faq_action)
    return actions


class BankingSupportPipeline:
    """Loads all models/indexes once; `run()` handles a single customer query."""

    def __init__(self):
        self.classifier = QueryClassifier()
        self.retriever = KnowledgeRetriever()
        get_encoder()  # load the embedding model up front, not on the first query

    def run(self, query: str, use_llm: bool = True, exclude_ids: set | None = None) -> dict:
        query = (query or "").strip()
        if not query:
            raise ValueError("Query text is empty.")
        analysis = self.classifier.classify(query)
        context = self.retriever.retrieve_context(query, exclude_ids)
        actions = suggest_actions(analysis["intent"], analysis["risk_level"], context["faqs"])
        response, generator = generate_response(query, context, analysis, actions, use_llm)
        return {"query": query, **analysis, "context": context, "actions": actions,
                "response": response, "generator": generator}
