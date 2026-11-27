import json
import secrets
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ai_model_constants import USERS_SEED_FILE_NAME
from reranking import query_reranking
from retriever import query_hybrid
from sql_rag import DATA_DIR, ensure_sql_files, query_registers

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

app = FastAPI(title="CounselBot")
sessions: dict[str, dict] = {}
UI_PATH = Path(__file__).resolve().parent / "static" / "index.html"


class LoginRequest(BaseModel):
    username: str
    password: str


class AskRequest(BaseModel):
    question: str
    mode: str


def authenticate(username: str, password: str) -> dict | None:
    ensure_sql_files()
    users = json.loads((DATA_DIR / USERS_SEED_FILE_NAME).read_text())
    for user in users:
        if secrets.compare_digest(user["username"], username) and secrets.compare_digest(user["password"], password):
            return user
    return None


def current_user(authorization: str | None) -> dict:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Sign in required")
    user = sessions.get(authorization.removeprefix("Bearer ").strip())
    if user is None:
        raise HTTPException(status_code=401, detail="Sign in required")
    return user


@app.get("/")
def home():
    return FileResponse(UI_PATH)


@app.post("/api/login")
def login(body: LoginRequest):
    user = authenticate(body.username.strip(), body.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Unknown username or password")
    token = secrets.token_urlsafe(32)
    sessions[token] = user
    return {
        "token": token,
        "display_name": user["display_name"],
        "role": user["role"],
        "matters": user["matters"],
    }


@app.post("/api/logout")
def logout(authorization: str | None = Header(default=None)):
    if authorization and authorization.startswith("Bearer "):
        sessions.pop(authorization.removeprefix("Bearer ").strip(), None)
    return {"ok": True}


@app.post("/api/ask")
def ask(body: AskRequest, authorization: str | None = Header(default=None)):
    user = current_user(authorization)
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Enter a question")

    try:
        if body.mode == "sql":
            result = query_registers(user["username"], question)
            return {"mode": "sql", **result, "sources": []}
        if body.mode == "hybrid":
            result = query_hybrid(question, user["role"], user["matters"])
            return {"mode": "hybrid", "sql": None, "row_count": None, **result}
        if body.mode == "rerank":
            result = query_reranking(question, user["role"], user["matters"])
            return {"mode": "rerank", "sql": None, "row_count": None, **result}
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    raise HTTPException(status_code=400, detail="Choose documents or the contract and case registers")
