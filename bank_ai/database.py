"""SQLite storage: normalised tickets / transactions tables plus a query audit log."""
import json
import sqlite3
from contextlib import contextmanager

import pandas as pd

from bank_ai.config import DB_PATH, TICKETS_CSV, TRANSACTIONS_CSV

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    date_created TEXT,
    channel TEXT,
    category TEXT,
    query_text TEXT,
    sentiment TEXT,
    risk_level TEXT,
    resolution_text TEXT,
    resolution_time_minutes INTEGER,
    resolved_by TEXT,
    customer_satisfaction INTEGER,
    escalated INTEGER
);
CREATE TABLE IF NOT EXISTS merchants (
    merchant_id INTEGER PRIMARY KEY AUTOINCREMENT,
    merchant_name TEXT UNIQUE NOT NULL,
    merchant_category TEXT
);
CREATE TABLE IF NOT EXISTS accounts (
    account_id TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS transactions (
    transaction_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts(account_id),
    merchant_id INTEGER NOT NULL REFERENCES merchants(merchant_id),
    txn_timestamp TEXT,
    amount_inr REAL,
    transaction_type TEXT,
    city TEXT,
    hour_of_day INTEGER,
    day_of_week TEXT,
    is_international INTEGER,
    velocity_flag INTEGER,
    geo_anomaly_flag INTEGER,
    high_amount_flag INTEGER,
    fraud_label INTEGER,
    fraud_reason TEXT
);
CREATE TABLE IF NOT EXISTS query_log (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    query_text TEXT,
    intent TEXT,
    sentiment TEXT,
    risk_level TEXT,
    actions_json TEXT,
    response_text TEXT
);
CREATE INDEX IF NOT EXISTS idx_tickets_category ON support_tickets(category);
CREATE INDEX IF NOT EXISTS idx_tickets_customer ON support_tickets(customer_id);
CREATE INDEX IF NOT EXISTS idx_txn_account ON transactions(account_id);
CREATE INDEX IF NOT EXISTS idx_txn_fraud ON transactions(fraud_label);
CREATE INDEX IF NOT EXISTS idx_txn_city ON transactions(city);
CREATE INDEX IF NOT EXISTS idx_log_created ON query_log(created_at);
"""


@contextmanager
def get_connection():
    """Yield a SQLite connection that commits on success and always closes."""
    conn = sqlite3.connect(DB_PATH)
    try:
        yield conn
        conn.commit()
    except sqlite3.Error:
        conn.rollback()
        raise
    finally:
        conn.close()


def _yes_no_to_int(series: pd.Series) -> pd.Series:
    return series.eq("Yes").astype(int)


def load_raw_data_into_db() -> None:
    """(Re)create the schema and load the CSV datasets into normalised tables."""
    tickets = pd.read_csv(TICKETS_CSV)
    txns = pd.read_csv(TRANSACTIONS_CSV)

    with get_connection() as conn:
        conn.executescript(
            "DROP TABLE IF EXISTS support_tickets; DROP TABLE IF EXISTS transactions;"
            "DROP TABLE IF EXISTS merchants; DROP TABLE IF EXISTS customers;"
            "DROP TABLE IF EXISTS accounts;"
        )
        conn.executescript(SCHEMA_SQL)

        conn.executemany("INSERT INTO customers VALUES (?)",
                         [(c,) for c in tickets.customer_id.unique()])
        ticket_rows = tickets.assign(escalated=_yes_no_to_int(tickets.escalated))[[
            "ticket_id", "customer_id", "date_created", "channel", "category", "query_text",
            "sentiment", "risk_level", "resolution_text", "resolution_time_minutes",
            "resolved_by", "customer_satisfaction", "escalated"]]
        conn.executemany(f"INSERT INTO support_tickets VALUES ({','.join('?' * 13)})",
                         ticket_rows.itertuples(index=False, name=None))

        merchants = txns[["merchant_name", "merchant_category"]].drop_duplicates("merchant_name")
        conn.executemany("INSERT INTO merchants (merchant_name, merchant_category) VALUES (?, ?)",
                         merchants.itertuples(index=False, name=None))
        merchant_ids = dict(conn.execute("SELECT merchant_name, merchant_id FROM merchants"))
        conn.executemany("INSERT INTO accounts VALUES (?)",
                         [(a,) for a in txns.account_id.unique()])

        flag_cols = ["is_international", "velocity_flag", "geo_anomaly_flag", "high_amount_flag"]
        txn_rows = txns.assign(merchant_id=txns.merchant_name.map(merchant_ids),
                               **{c: _yes_no_to_int(txns[c]) for c in flag_cols})[[
            "transaction_id", "account_id", "merchant_id", "timestamp", "amount_inr",
            "transaction_type", "city", "hour_of_day", "day_of_week", *flag_cols,
            "fraud_label", "fraud_reason"]]
        txn_rows = txn_rows.astype(object).where(txn_rows.notna(), None)
        conn.executemany(f"INSERT INTO transactions VALUES ({','.join('?' * 15)})",
                         txn_rows.itertuples(index=False, name=None))


def log_query(result: dict) -> None:
    """Persist one pipeline result to the audit log; failures never break the UI."""
    try:
        with get_connection() as conn:
            conn.executescript(SCHEMA_SQL)
            conn.execute(
                "INSERT INTO query_log (query_text, intent, sentiment, risk_level, actions_json,"
                " response_text) VALUES (?, ?, ?, ?, ?, ?)",
                (result["query"], result["intent"], result["sentiment"]["label"],
                 result["risk_level"], json.dumps(result["actions"]), result["response"]))
    except sqlite3.Error as exc:
        print(f"[warn] could not log query: {exc}")


def fetch_dataframe(sql: str, params: tuple = ()) -> pd.DataFrame:
    """Run a read-only parameterised query and return a DataFrame."""
    with get_connection() as conn:
        return pd.read_sql_query(sql, conn, params=params)
