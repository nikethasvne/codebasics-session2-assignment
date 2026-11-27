GROQ_MODEL = "openai/gpt-oss-20b"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "counsel_bot"

GITHUB_RAW_BASE = "https://raw.githubusercontent.com/nikethasvne/veridian_legal_dataset/main"
MANIFEST_FILE_NAME = "manifest.json"
USERS_SEED_FILE_NAME = "users_seed.json"
MANIFEST_FILE = f"{GITHUB_RAW_BASE}/{MANIFEST_FILE_NAME}"
USERS_SEED_FILE = f"{GITHUB_RAW_BASE}/{USERS_SEED_FILE_NAME}"

QDRANT_PATH = "/tmp/counsel_bot"