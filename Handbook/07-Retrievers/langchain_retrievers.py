"""Learn LangChain dense retrieval and MMR with an in-memory vector store.

Run from the repository root:
    uv add langchain-core langchain-huggingface sentence-transformers
    uv run python Handbook/07-Retrievers/langchain_retrievers.py

The first run downloads a public embedding model. No API key or database server
is required. Results are illustrative and depend on the model and environment.
"""

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings


def print_documents(title: str, documents: list[Document]) -> None:
    """Show the text and source returned by a retriever."""
    print(f"\n{title}")
    if not documents:
        print("  No documents returned.")
    for rank, document in enumerate(documents, start=1):
        print(f"  {rank}. [{document.metadata['source']}] {document.page_content}")


def main() -> None:
    # Each Document is already a short chunk. In a real pipeline, load and
    # split source documents first; keep metadata for citations and filtering.
    documents = [
        Document(page_content="RAG retrieves passages before generating an answer.", metadata={"source": "rag", "topic": "retrieval"}),
        Document(page_content="Dense retrieval uses embeddings to find semantically related text.", metadata={"source": "dense", "topic": "retrieval"}),
        Document(page_content="Vector search compares query and document embeddings.", metadata={"source": "vectors", "topic": "retrieval"}),
        Document(page_content="BM25 ranks documents using query term matches and document statistics.", metadata={"source": "bm25", "topic": "retrieval"}),
        Document(page_content="Sourdough bread rises with a fermented starter.", metadata={"source": "bread", "topic": "cooking"}),
    ]

    # The first use downloads the model from Hugging Face. It runs locally;
    # no documents or queries are sent to a hosted embedding API.
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True},
        query_encode_kwargs={"normalize_embeddings": True},
    )

    # Indexing: embed the documents and store their vectors and metadata.
    # This store is in memory and is rebuilt each time the program runs.
    store = InMemoryVectorStore.from_documents(documents, embedding=embeddings)
    question = "How can embeddings find relevant documents?"

    # A retriever is a query-to-documents interface. invoke embeds the query,
    # searches the store, and returns up to k Document objects (no scores).
    dense = store.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    print_documents("Dense similarity retriever", dense.invoke(question))

    # MMR first fetches candidate documents, then balances query relevance with
    # diversity among the selected documents. fetch_k must be at least k.
    # lambda_mult=1 favors relevance; 0 favors diversity. It is not a score.
    mmr = store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 3, "fetch_k": 5, "lambda_mult": 0.5},
    )
    print_documents("MMR retriever", mmr.invoke(question))

    # A retriever returns Documents only. Use the vector store method when raw
    # similarity scores are needed; their meaning depends on the store/metric.
    print("\nVector-store similarity scores (higher cosine is closer here):")
    for document, score in store.similarity_search_with_score(question, k=3):
        print(f"  [{document.metadata['source']}] score={score:.4f}: {document.page_content}")

    # Try: ask for an exact identifier, vary k, or change lambda_mult. Observe
    # the returned sources rather than assuming a particular ranking.


if __name__ == "__main__":
    main()
