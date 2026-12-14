# AI-Powered Banking Support & Fraud Intelligence System (NLP + RAG)

An AI assistant for bank support agents. It reads a customer query, works out the **intent**,
**sentiment/urgency** and **risk level**, retrieves the relevant **bank policies, similar past cases
and FAQ answers** from a FAISS vector index, and generates a grounded **response** with
**suggested next actions** (block card, escalate, request documents). A second module scores
individual **transactions** for fraud.

**Example:** *"I see a transaction of ₹10,000 I didn't make"* → Intent **Fraud** (96%) ·
Sentiment **Urgent** · Risk **High ⚠️** · Actions: block card, raise dispute, escalate to the fraud team ·
Response cites *Fraud Handling Policy* (zero liability if reported within 3 working days).

## Architecture

```
User query
   ↓
NLP layer ── Intent classifier (MiniLM embeddings + Logistic Regression)
          └─ Sentiment / urgency (lexicon rules)
   ↓
Retriever ── FAISS (cosine) over 251 docs: policy sections · past tickets · FAQ pairs
   ↓
Risk ─────── ML risk model  +  Fraud Policy §5 rules (amount bands, red-flag keywords) → max()
   ↓
Action layer ─ playbook by (intent, risk) + closest FAQ's suggested action
   ↓
Generator ── LLM over retrieved context: local Qwen2.5-1.5B-Instruct (free, offline)
             or Claude if ANTHROPIC_API_KEY is set; extractive template as last fallback
   ↓
Outputs: response · risk level · suggested actions · sources  (logged to SQLite)
```

## Project layout

| Path | Purpose |
|---|---|
| `files/` | Provided datasets: tickets, transactions, QA pairs, 4 policy documents |
| `bank_ai/config.py` | Paths and constants |
| `bank_ai/database.py` | Normalised SQLite schema (customers, tickets, accounts, merchants, transactions, query_log) with indexes |
| `bank_ai/retriever.py` | Policy chunking by section, embeddings, FAISS index build and search |
| `bank_ai/classifiers.py` | Intent, query-risk and fraud models; sentiment lexicon; amount extraction; policy risk rules |
| `bank_ai/generator.py` | Grounded response generation (local Qwen LLM, optional Claude, template fallback) |
| `bank_ai/pipeline.py` | End-to-end pipeline and the action playbook |
| `build_artifacts.py` | Builds the DB, FAISS index and all models into `artifacts/` |
| `evaluate.py` | Retrieval relevance, response accuracy and data-quality checks → `artifacts/metrics.json` |
| `app.py` | Streamlit dashboard |
| `tests/` | Unit tests for the rule-based logic |

## Setup

```powershell
pip install -r requirements.txt
python build_artifacts.py      # ~1 min; downloads the MiniLM embedding model on first run
python evaluate.py             # optional: writes metrics shown in the app
streamlit run app.py
```

**LLM:** responses are written by **Qwen2.5-1.5B-Instruct**, an open-source model that runs locally
(GPU if available, otherwise CPU). It is downloaded once (~3 GB) on the first query and then works offline,
with no API key. Optional: set `ANTHROPIC_API_KEY` to use Claude instead. Turning the LLM toggle off
in the app builds the answer from the retrieved FAQ / past resolution / policy citation.

Run tests: `python -m pytest tests`

## Demo walkthrough

1. **Customer query tab.** Pick a sample or type a query and click *Analyze query*. You'll see the intent
   with confidence, sentiment and urgency, a colour-coded risk badge, the detected amount, the
   suggested response, the next actions, *Why this risk level?*, and the retrieved policies, cases
   and FAQs with similarity scores. Every query is written to the `query_log` table.
2. **Transaction risk tab.** Enter transaction details to get a fraud probability and a risk band.
   Below that, browse the 2,000 transactions from SQLite with filters (label, city, minimum amount)
   and pagination (25 rows per page).
3. **Metrics tab.** All evaluation numbers, the per-query RAG results and the recent query log.

## Results

| Metric | Value | How it is measured |
|---|---|---|
| Intent accuracy on **unseen query templates** | **87.5%** (macro-F1 0.875) | GroupKFold by template; tickets come from 40 templates, so a random split would leak near-duplicates |
| Intent accuracy on QA hold-out | **100%** (20/20) | Hand-written QA questions never seen in training |
| Policy document Hit@3 | **100%** | Is the expected policy (from the QA `policy_ref`) in the top 3? |
| Policy section Hit@3 | **69%** | Is the exact § section in the top 3? |
| Policy MRR | **0.91** | |
| Similar-case category precision@3 | **100%** | Retrieved past tickets share the query's category |
| Response semantic similarity to reference answer | **0.615** with local LLM (template: 0.59); ≥0.7 for 30% of answers (template: 15%) | Cosine similarity of MiniLM embeddings, leave-one-out (the QA pair itself is hidden) |
| End-to-end risk accuracy | **85%** | Final risk (ML + rules) vs the QA `risk_level` |
| Fraud model (RandomForest) | ROC-AUC 1.00 | 25% stratified hold-out |

### Honest notes on the data

- **Sentiment labels are noise.** A chi-square test of query template vs. ticket `sentiment` gives
  p = 0.12: the labels are independent of the text. No model can learn them, so sentiment and urgency
  use a transparent lexicon instead.
- **The fraud dataset is trivially separable.** Every fraud row is international, and AUC stays at 1.0
  even with the flag columns removed (merchant category and city give it away). The model works, but
  real-world performance would be much lower than 1.0.
- **Query-risk ML alone generalises poorly** (47.5% on unseen templates), because ticket risk is tied
  to the template rather than the wording. That's why it's combined with the explicit rules from
  Fraud Policy §5 (amount > ₹50k → High, ₹10k–50k fraud → Medium, OTP/phishing/"didn't make" → High),
  which raises end-to-end risk accuracy to 85%.

## Coding practices

PEP 8, modular package, docstrings throughout. Parameterised SQL with transactional commit and
rollback. Try/except around LLM calls (Claude API errors, local model load/OOM), falling back to the template.
Streamlit caches models (`st.cache_resource`) and lookups (`st.cache_data`) and paginates the
transaction browser.
