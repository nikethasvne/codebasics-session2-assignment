# CounselBot

An advanced RAG app for the CodeBasics session 2 assignment. Signed-in users ask about Veridian legal documents or about the contract and litigation registers. Answers stay inside that user's role and assigned matters.

The source material is synthetic. Veridian Industries, the matters, and the people in the dataset are fictional.

## What it does

Users sign in with an account from `users_seed.json`. Each account has a role and a list of matters. A matter id of `*` means every matter.

The question box has three modes:

- **Documents, hybrid search then rerank.** Chunks are retrieved from Qdrant with dense MiniLM vectors and sparse BM25 vectors, filtered by role and matter, then reranked with a cross-encoder.
- **Documents, hybrid search.** The same filtered hybrid retrieval, without the reranker.
- **Contracts and litigation cases.** A SQL question is run against `veridian_legal.db`. The model only sees the tables that role may query, and only rows whose `matter_id` is `NONE` or one of the user's matters.

Document access comes from `manifest.json`. SQL table access is built from the same file: the `contracts` collection maps to `contracts_register`, and the `litigation` collection maps to `litigation_cases`.

## Requirements

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- A [Groq API key](https://console.groq.com/)

## Setup

```bash
cd codebasics-session2-assignment
uv sync
```

Create a `.env` file in the project root. This file is gitignored.

```bash
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

The legal dataset is downloaded into `data/` on first use from [veridian_legal_dataset](https://github.com/nikethasvne/veridian_legal_dataset). That folder is gitignored. The Qdrant index is stored at `/tmp/counsel_bot`.

## Run the app

```bash
.venv/bin/python -m uvicorn app:app --app-dir src/main --host 127.0.0.1 --port 8765
```

Open http://127.0.0.1:8765.

Every demo account uses the password `demo@123`.

| User id | Role | Matters |
|---|---|---|
| `gc.sharma` | General counsel | All |
| `adv.rao` | Corporate counsel | MTR-017 |
| `adv.nair` | Corporate counsel | MTR-031 |
| `adv.khan` | Litigation counsel | MTR-031, MTR-044 |
| `adv.iyer` | Litigation counsel | MTR-044 |
| `comp.deshpande` | Compliance officer | MTR-023 |
| `comp.bose` | Compliance officer | None |
| `para.sneha` | Paralegal | MTR-017 |

A user also sees documents and register rows whose `matter_id` is `NONE`, when their role is allowed to see that collection or table.

## Command-line checks

Load and index the documents. `reload_index=False` skips indexing when `counsel_bot` already has points.

```bash
.venv/bin/python src/main/runner.py
```

Ask the SQL registers directly:

```bash
.venv/bin/python src/main/sql_rag.py
```

Inspect the database:

```bash
sqlite3 data/veridian_legal.db
```

## Layout

| Path | Purpose |
|---|---|
| `src/main/app.py` | FastAPI login and question API |
| `src/main/static/index.html` | Sign-in and question page |
| `src/main/pdf_reader.py` | Downloads the dataset and starts indexing |
| `src/main/chunking.py` | Docling hybrid chunking, with role and matter metadata |
| `src/main/qdrant.py` | Local hybrid Qdrant index |
| `src/main/retriever.py` | Hybrid retrieval and the access filter |
| `src/main/reranking.py` | Cross-encoder rerank on top of hybrid retrieval |
| `src/main/sql_rag.py` | Text-to-SQL with role and matter limits |
| `src/main/ai_model_constants.py` | Model names, dataset URLs, and the Qdrant path |
