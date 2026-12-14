"""Central paths and constants shared by every module."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "files"
ARTIFACT_DIR = ROOT_DIR / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)

TICKETS_CSV = DATA_DIR / "01_support_tickets.csv"
TRANSACTIONS_CSV = DATA_DIR / "02_transactions.csv"
QA_PAIRS_JSON = DATA_DIR / "04_qa_pairs.json"
POLICY_FILES = sorted(DATA_DIR.glob("*_policy.txt"))

DB_PATH = ARTIFACT_DIR / "banking_support.db"
FAISS_INDEX_PATH = ARTIFACT_DIR / "knowledge.faiss"
KNOWLEDGE_META_PATH = ARTIFACT_DIR / "knowledge_meta.json"
INTENT_MODEL_PATH = ARTIFACT_DIR / "intent_model.joblib"
RISK_MODEL_PATH = ARTIFACT_DIR / "risk_model.joblib"
FRAUD_MODEL_PATH = ARTIFACT_DIR / "fraud_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "claude-opus-5-5"
LOCAL_LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"  # open-source, ~3 GB, runs offline

# Ticket categories are normalised to these intent labels.
INTENT_LABEL_MAP = {"Fraud/Unauthorized": "Fraud"}
RISK_ORDER = {"Low": 0, "Medium": 1, "High": 2}
