from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from typing import List, Tuple

from ai_model_constants import EMBED_MODEL, COLLECTION_NAME, QDRANT_PATH

def qdrantInitializer() -> Tuple[HuggingFaceEmbeddings, FastEmbedSparse]:
    # Dense embeddings — semantic understanding
    dense_embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu", "local_files_only": True},
        encode_kwargs={"normalize_embeddings": True}
    )

    sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25", batch_size=32)
    
    # print("Dense embedding model:", EMBED_MODEL)
    # print("Sparse embedding model: Qdrant/BM25")
    return dense_embeddings, sparse_embeddings

def index_documents(documents: List[Document]) -> None:
    dense_embeddings, sparse_embeddings = qdrantInitializer()

    vectorstore = QdrantVectorStore.from_documents(
        documents=documents,
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        path=QDRANT_PATH,
        collection_name=COLLECTION_NAME,
        retrieval_mode=RetrievalMode.HYBRID,
    )
    print("Both dense (semantic) and sparse (BM25) vectors stored.")
    print(f"✅ Indexed {len(documents)} documents into Qdrant collection '{COLLECTION_NAME}'")
    vectorstore.client.close()

#get qdrant vectorstore from /tmp/my_lang_vs
def get_qdrant_vectorstore() -> QdrantVectorStore:
    dense_embeddings, sparse_embeddings = qdrantInitializer()
    client = QdrantClient(path=QDRANT_PATH)
    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
    )

def close_qdrant_connection(vectorstore: QdrantVectorStore) -> None:
    vectorstore.client.close()