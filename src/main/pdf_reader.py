import json
from pathlib import Path

import requests
from docling.chunking import HybridChunker
from transformers import AutoTokenizer
from langchain_core.documents import Document
from docling.document_converter import DocumentConverter
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from chunking import counsel_documents_chunking
from ai_model_constants import GITHUB_RAW_BASE, MANIFEST_FILE, USERS_SEED_FILE, \
  MANIFEST_FILE_NAME, USERS_SEED_FILE_NAME, COLLECTION_NAME, QDRANT_PATH

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

def download(url: str, dest: Path) -> Path:
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(response.content)
    return dest

def init_counsel_documents_rag_pipeline(reload_index: bool = False) -> None:
    if(not reload_index):
        client = QdrantClient(path=QDRANT_PATH)
        try:
            already_loaded = (
                client.collection_exists(COLLECTION_NAME)
                and client.count(COLLECTION_NAME).count > 0
            )
        finally:
            client.close()
        if already_loaded:
            print(f"Collection '{COLLECTION_NAME}' already has data. Skipping load.")
            return

    manifest_path = download(MANIFEST_FILE, DATA_DIR / MANIFEST_FILE_NAME)
    users_path = download(USERS_SEED_FILE, DATA_DIR / USERS_SEED_FILE_NAME)
    manifest = json.loads(manifest_path.read_text())
    for doc_manifest_entry in manifest:
        relative_path = doc_manifest_entry["path"]
        doc_full_path = download(f"{GITHUB_RAW_BASE}/{relative_path}", DATA_DIR / relative_path)

        # print the doc_manifest_entry details in multiple lines
        # print(f"doc_id: {doc_manifest_entry['doc_id']}")
        # print(f"source_document: {doc_manifest_entry['source_document']}")
        # print(f"roles: {','.join(doc_manifest_entry['access_roles'])}")
        # print(f"matter: {doc_manifest_entry['matter_id']}")
        # print(f"collection: {doc_manifest_entry['collection']}")
        # print(f"doc_full_path: {doc_full_path}")
        # print(f"{doc_manifest_entry['doc_id']} {doc_manifest_entry['source_document']} \n\
        #          roles={','.join(doc_manifest_entry['access_roles'])} \n\
        #          matter={doc_manifest_entry['matter_id']} → {doc_full_path}")

        counsel_documents_chunking(doc_full_path, doc_manifest_entry)

if __name__ == "__main__":
    init_counsel_documents_rag_pipeline()