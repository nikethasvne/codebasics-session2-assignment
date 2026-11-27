import json
import re
import sqlite3
from pathlib import Path

import requests
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from ai_model_constants import (
    GITHUB_RAW_BASE,
    GROQ_MODEL,
    MANIFEST_FILE,
    MANIFEST_FILE_NAME,
    USERS_SEED_FILE,
    USERS_SEED_FILE_NAME,
)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DB_NAME = "veridian_legal.db"
DB_PATH = DATA_DIR / DB_NAME
DB_URL = f"{GITHUB_RAW_BASE}/{DB_NAME}"

# Manifest collections use these names. The SQL tables do not appear in the file.
COLLECTION_TABLES = {
    "contracts": "contracts_register",
    "litigation": "litigation_cases",
}

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

def ensure_sql_files() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for url, dest in (
        (USERS_SEED_FILE, DATA_DIR / USERS_SEED_FILE_NAME),
        (MANIFEST_FILE, DATA_DIR / MANIFEST_FILE_NAME),
        (DB_URL, DB_PATH),
    ):
        if dest.exists():
            continue
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        dest.write_bytes(response.content)

def load_user(username: str) -> dict:
    ensure_sql_files()
    users = json.loads((DATA_DIR / USERS_SEED_FILE_NAME).read_text())
    for user in users:
        if user["username"] == username:
            return user
    raise ValueError(f"Unknown user: {username}")

def table_access_roles() -> dict[str, set[str]]:
    """Roles that may query each SQL table, taken from manifest access_roles."""
    ensure_sql_files()
    manifest = json.loads((DATA_DIR / MANIFEST_FILE_NAME).read_text())
    access = {table: set() for table in COLLECTION_TABLES.values()}
    for entry in manifest:
        table = COLLECTION_TABLES.get(entry["collection"])
        if table is None:
            continue
        access[table].update(entry["access_roles"])
    return access

def allowed_tables(role: str) -> list[str]:
    return [table for table, roles in table_access_roles().items() if role in roles]

def matter_clause(matters: list[str]) -> str:
    if "*" in matters:
        return "1 = 1"
    allowed = ["NONE"]
    for matter in matters:
        if not re.fullmatch(r"MTR-\d{3}", matter):
            raise ValueError(f"Unexpected matter id: {matter}")
        allowed.append(matter)
    quoted = ", ".join(f"'{matter}'" for matter in allowed)
    return f"matter_id IN ({quoted})"

def _read_only_authorizer(action, arg1, arg2, db_name, source):
    allowed = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_TRANSACTION,
    }
    if hasattr(sqlite3, "SQLITE_RECURSIVE"):
        allowed.add(sqlite3.SQLITE_RECURSIVE)
    if action in allowed:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY

def open_scoped_db(user: dict) -> sqlite3.Connection:
    """Copy only the tables and matter rows this user is allowed to see."""
    ensure_sql_files()
    scoped = sqlite3.connect(":memory:")
    scoped.row_factory = sqlite3.Row
    scoped.execute("ATTACH DATABASE ? AS legal", (str(DB_PATH),))
    clause = matter_clause(user["matters"])
    for table in allowed_tables(user["role"]):
        scoped.execute(f"CREATE TABLE {table} AS SELECT * FROM legal.{table} WHERE {clause}")
    scoped.execute("DETACH DATABASE legal")
    scoped.set_authorizer(_read_only_authorizer)
    return scoped

def schema_text(connection: sqlite3.Connection) -> str:
    rows = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL"
    ).fetchall()
    if not rows:
        return ""
    return "\n".join(row["sql"] for row in rows)

def clean_sql(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    return text.strip().rstrip(";")

def assert_read_only(sql: str) -> str:
    if not re.match(r"^\s*(select|with)\b", sql, flags=re.IGNORECASE):
        raise ValueError("Only a single SELECT query is allowed.")
    if ";" in sql:
        raise ValueError("Only a single SQL statement is allowed.")
    if re.search(
        r"\b(insert|update|delete|drop|alter|attach|detach|pragma|create|replace|grant|vacuum)\b",
        sql,
        flags=re.IGNORECASE,
    ):
        raise ValueError("Only a read-only SELECT query is allowed.")
    return sql


def rows_from_sql(connection: sqlite3.Connection, sql: str) -> list[dict]:
    cursor = connection.execute(sql)
    return [dict(row) for row in cursor.fetchall()]

def _llm() -> ChatGroq:
    return ChatGroq(model=GROQ_MODEL, temperature=0, reasoning_format="hidden")

def generate_sql(question: str, schema: str) -> str:
    response = _llm().invoke(
        [
            (
                "system",
                "Write one SQLite SELECT for the question. "
                "Amounts named *_inr_lakh are rupees in lakh. Dates are YYYY-MM-DD. "
                "The tables are already limited to this user's role and matters. "
                "Return only the SQL.",
            ),
            ("human", f"Schema:\n{schema}\n\nQuestion: {question}"),
        ]
    )
    return assert_read_only(clean_sql(response.content))

def answer_from_rows(question: str, sql: str, rows: list[dict]) -> str:
    preview = rows[:50]
    response = _llm().invoke(
        [
            (
                "system",
                "Answer the legal-operations question using only these SQL rows. "
                "Amounts are in INR lakh. If there are no rows, say the user has no visible records. "
                "Do not invent rows.",
            ),
            ("human", f"Question: {question}\nSQL: {sql}\nRows: {json.dumps(preview, default=str)}"),
        ]
    )
    return response.content.strip()

def query_registers(username: str, question: str) -> dict:
    user = load_user(username)
    tables = allowed_tables(user["role"])
    if not tables:
        return {
            "answer": (
                f"{user['display_name']} ({user['role']}) cannot query the contract "
                "or litigation registers."
            ),
            "sql": None,
            "row_count": 0,
        }

    connection = open_scoped_db(user)
    try:
        schema = schema_text(connection)
        sql = generate_sql(question, schema)
        try:
            rows = rows_from_sql(connection, sql)
        except sqlite3.OperationalError as error:
            return {
                "answer": f"Query was not allowed for this role: {error}",
                "sql": sql,
                "row_count": 0,
            }
        return {
            "answer": answer_from_rows(question, sql, rows),
            "sql": sql,
            "row_count": len(rows),
        }
    finally:
        connection.close()

def answer_question(username: str, question: str) -> str:
    result = query_registers(username, question)
    if not result["sql"]:
        return result["answer"]
    return (
        f"SQL: {result['sql']}\nRows: {result['row_count']}\n\n{result['answer']}"
    )

if __name__ == "__main__":
    print(answer_question("adv.rao", "How many active high-risk contracts are there?"))
    print(answer_question("adv.rao", "How many active litigation cases are there?"))
    print(answer_question("adv.rao", "What is the total amount of litigation cases?"))
    print(answer_question("adv.khan", "What is the total amount of litigation cases?"))

