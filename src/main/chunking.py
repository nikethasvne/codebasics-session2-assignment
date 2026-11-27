from docling.chunking import HybridChunker
from transformers import AutoTokenizer
from langchain_core.documents import Document
from docling.document_converter import DocumentConverter
from langchain_qdrant import QdrantVectorStore
from qdrant import index_documents
from ai_model_constants import EMBED_MODEL
from pathlib import Path

# Chunking the counsel documents
def counsel_documents_chunking(doc_path: Path, doc_manifest_entry: dict) -> QdrantVectorStore:
    converter = DocumentConverter()
    dl_doc = converter.convert(doc_path).document
    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
    chunker = HybridChunker(
        tokenizer=tokenizer,   # aligns chunk size to the embedding model's token limit
        max_tokens=128,        # max tokens per chunk
        merge_peers=True,      # merge undersized sibling chunks under the same heading
    )
    chunk_iter = chunker.chunk(dl_doc=dl_doc)
    pdf_docs = []
    for chunk in chunk_iter:
        pdf_docs.append(Document(
            page_content=chunker.serialize(chunk=chunk),
            metadata={"doc_id": doc_manifest_entry['doc_id'],
                      "source": doc_manifest_entry['source_document'],
                      "roles": ', '.join(doc_manifest_entry['access_roles']),
                      "matter_id": doc_manifest_entry['matter_id'],
                      "collection": doc_manifest_entry['collection']}
        ))

    # print(f"Created {len(pdf_docs)} chunks")
    # print(f"\nSample chunk (note the heading prepended by serialize()):")
    print(pdf_docs[0].page_content[:300])
    index_documents(pdf_docs)