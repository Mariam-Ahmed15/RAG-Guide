"""Explore LangChain similarity search with a local, in-memory Chroma store.

From the repository root:
    uv add langchain-chroma langchain-huggingface sentence-transformers
    uv run python "Handbook/06-Similarity-Search-With-Scores/similarity_search.py"

No API key is needed. The first run downloads the public Hugging Face model.
The example collection is in memory and disappears when the process ends.
"""

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


def main() -> None:
    # 1. Load a local model that converts both documents and queries to vectors.
    # A shared, compatible embedding space is essential for meaningful search.
    # Unit normalization does not change the number of embedding dimensions.
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True},
        query_encode_kwargs={"normalize_embeddings": True},
    )

    # 2. Each Document holds a text passage plus metadata. Real RAG documents
    # are normally loaded, cleaned, and split before they reach this step.
    documents = [
        Document(
            page_content="A vector database searches embeddings for related passages.",
            metadata={"source": "vector-guide", "topic": "rag"},
        ),
        Document(
            page_content="RAG retrieves useful context before generating an answer.",
            metadata={"source": "rag-guide", "topic": "rag"},
        ),
        Document(
            page_content="Chunking splits a long document into smaller pieces.",
            metadata={"source": "chunking-guide", "topic": "rag"},
        ),
        Document(
            page_content="Bread is made by baking dough made from flour and water.",
            metadata={"source": "recipe", "topic": "food"},
        ),
    ]

    # 3. Create a fresh Chroma collection. Because there is no persist_directory,
    # this example uses an in-memory store. Explicitly select cosine distance;
    # Chroma's default for a new local collection would otherwise be squared L2.
    store = Chroma(
        collection_name="handbook_similarity_example",
        embedding_function=embeddings,
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
    # add_documents embeds the page contents and stores vectors, text, and
    # metadata. Stable unique IDs let you find these records later.
    store.add_documents(documents=documents, ids=["vector", "rag", "chunk", "bread"])

    question = "How can I find relevant passages using embeddings?"

    # 4. similarity_search embeds the question with the same embedding object
    # and returns at most k Document objects, ordered by their vector proximity.
    print(f"Question: {question}\n")
    print("Similarity search (documents only):")
    for document in store.similarity_search(question, k=3):
        print(f"  {document.metadata['source']}: {document.page_content}")

    # 5. The Chroma integration's with_score method returns (Document, distance)
    # pairs. Since this collection uses cosine distance, SMALLER means closer.
    # A distance is not a probability and does not prove the passage is correct.
    print("\nSimilarity search with cosine distances:")
    for document, distance in store.similarity_search_with_score(question, k=3):
        # For cosine distance only, 1 - distance gives cosine similarity.
        similarity = 1.0 - distance
        print(
            f"  {document.metadata['source']}: distance={distance:.4f}, "
            f"cosine similarity={similarity:.4f}"
        )
        print(f"    {document.page_content}")

    # 6. filter restricts eligible documents using metadata before returning
    # matches. It does not replace application-level permission checks.
    print("\nResults filtered to topic='rag':")
    filtered = store.similarity_search_with_score(
        question, k=2, filter={"topic": "rag"}
    )
    for document, distance in filtered:
        print(f"  {document.metadata['source']}: distance={distance:.4f}")

    # Try it: change the question, k, or topic filter and inspect the results.
    # Exact scores and rankings depend on the model and software environment.


if __name__ == "__main__":
    main()
