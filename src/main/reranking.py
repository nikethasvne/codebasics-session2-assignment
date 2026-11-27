from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from retriever import get_hybrid_retriever
from qdrant import get_qdrant_vectorstore
from qdrant import close_qdrant_connection

from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq
from ai_model_constants import GROQ_MODEL

def get_reranking_retriever(vectorstore, role: str, matter_ids: list[str]) -> Runnable:
    llm = ChatGroq(
        model=GROQ_MODEL,
        temperature=0,
        max_tokens=None,
        reasoning_format="parsed",
        timeout=None,
        max_retries=2,
    )

    hybrid_retriever = get_hybrid_retriever(vectorstore, role, matter_ids)

    # Prompt template
    # Generate a System Prompt for the Counsel Bot that includes the topic, role and matter required to fetch the documents.
    system_prompt = """You are a helpful Counsel Bot for a law firm.
    The context below is document chunks already filtered for this user's role and matters.
    Answer the question using those chunks. A question may be a document name: if a chunk
    is from that document, summarize what the chunk says, including its title, matter, and date.
    Say "I don't have that information." only when none of the chunks are about the question.
    Keep answers concise and friendly.

    Context: {context}"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # Load cross-encoder model (downloads ~270MB on first run)
    cross_encoder = HuggingFaceCrossEncoder(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        model_kwargs={"local_files_only": True},
    )

    # Wrap it as a LangChain document compressor
    reranker = CrossEncoderReranker(
        model=cross_encoder,
        top_n=3           # keep only top-3 after reranking
    )

    print("✅ Cross-encoder reranker ready")
    print("Model: cross-encoder/ms-marco-MiniLM-L-6-v2")

    broad_retriever = get_hybrid_retriever(vectorstore, role, matter_ids)

    reranking_retriever = ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=broad_retriever
    )

    reranking_rag_chain = create_retrieval_chain(
        reranking_retriever,
        create_stuff_documents_chain(llm, prompt)
    )

    return reranking_rag_chain

def query_reranking(question: str, role: str, matter_ids: list[str]) -> dict:
    from retriever import source_details

    vectorstore = get_qdrant_vectorstore()
    try:
        reranking_retriever = get_reranking_retriever(vectorstore, role, matter_ids)
        result = reranking_retriever.invoke({"input": question})
    finally:
        close_qdrant_connection(vectorstore)
    return {"answer": result["answer"], "sources": source_details(result["context"])}

def ask_reranking(question: str, role: str, matter_ids: list[str]):
    result = query_reranking(question, role, matter_ids)
    print(f"Question: {question}")
    print(f"\nAnswer: {result['answer']}")
    print(f"\nSources retrieved:")
    for i, doc in enumerate(result["sources"], 1):
        print(f"  [{i}] source={doc['source']}  roles={doc['roles']} matter_id={doc['matter_id']}")
        print(f"Document Content:\n{doc['excerpt']}")
    print("-" * 60)
    return result