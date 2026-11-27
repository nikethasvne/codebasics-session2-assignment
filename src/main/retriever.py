from langchain_groq import ChatGroq
from ai_model_constants import GROQ_MODEL
from langchain_core.documents import Document
from qdrant import index_documents
from qdrant import get_qdrant_vectorstore
from qdrant import close_qdrant_connection
from qdrant_client.http import models

from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

def access_filter(role: str, matter_ids: list[str]) -> models.Filter:
    role_condition = models.FieldCondition(
        key="metadata.roles",
        match=models.MatchText(text=role),
    )
    # "*" means every matter, so only the role restricts the search.
    if "*" in matter_ids:
        return models.Filter(must=[role_condition])

    allowed_matters = ["NONE"]
    for matter_id in matter_ids:
        if matter_id != "NONE" and matter_id not in allowed_matters:
            allowed_matters.append(matter_id)
    return models.Filter(
        must=[
            role_condition,
            models.FieldCondition(
                key="metadata.matter_id",
                match=models.MatchAny(any=allowed_matters),
            ),
        ]
    )

def get_hybrid_retriever(vectorstore, role: str, matter_ids: list[str]) -> Runnable:
    # Create a retriever in HYBRID mode
    hybrid_retriever = vectorstore.as_retriever(
        search_kwargs={
            "k": 10,
            "filter": access_filter(role, matter_ids)
        } # retrieve top-5 docs with the given role and matter_id
    )
    return hybrid_retriever    

def get_hybrid_rag_chain(vectorstore, role: str, matter_ids: list[str]):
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

    # Build the chain
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    hybrid_rag_chain = create_retrieval_chain(hybrid_retriever, question_answer_chain)

    print("✅ Hybrid RAG chain ready")
    return hybrid_rag_chain

def source_details(documents) -> list[dict]:
    details = []
    for doc in documents:
        details.append({
            "source": doc.metadata.get("source", "unknown"),
            "roles": doc.metadata.get("roles", ""),
            "matter_id": doc.metadata.get("matter_id", ""),
            "excerpt": doc.page_content,
        })
    return details

def query_hybrid(question: str, role: str, matter_ids: list[str]) -> dict:
    vectorstore = get_qdrant_vectorstore()
    try:
        hybrid_rag_chain = get_hybrid_rag_chain(vectorstore, role, matter_ids)
        result = hybrid_rag_chain.invoke({"input": question})
    finally:
        close_qdrant_connection(vectorstore)
    return {"answer": result["answer"], "sources": source_details(result["context"])}

def ask_hybrid(question: str, role: str, matter_ids: list[str]):
    result = query_hybrid(question, role, matter_ids)
    print(f"Question: {question}")
    print(f"\nAnswer: {result['answer']}")
    print(f"\nSources retrieved:")
    for i, doc in enumerate(result["sources"], 1):
        print(f"  [{i}] source={doc['source']}  roles={doc['roles']} matter_id={doc['matter_id']}")
        print(f"Document Content:\n{doc['excerpt']}")
    print("-" * 60)
    return result