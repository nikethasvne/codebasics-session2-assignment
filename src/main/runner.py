from retriever import ask_hybrid
from dotenv import load_dotenv
from pdf_reader import init_counsel_documents_rag_pipeline
from reranking import ask_reranking

if __name__ == "__main__":
    load_dotenv()
    # Load the documents into the vector database
    init_counsel_documents_rag_pipeline(reload_index=False)

    # Ask the hybrid retriever a question
    # ask_hybrid("Project Falcon Due Diligence Memo", "corporate_counsel", ["MTR-031", "MTR-017"])

    #Ask the reranking retriever a question
    ask_reranking("Project Falcon Due Diligence Memo", "corporate_counsel", ["MTR-031", "MTR-017"])