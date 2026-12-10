"""Learn the core Chroma workflow using a local, persistent collection.

Run from the repository root after installing dependencies:
    uv add chromadb sentence-transformers
    uv run python "Handbook/05-Chroma-Vector-Database/chroma_hands_on.py"

The first run downloads a public embedding model. The database is saved in
./chroma_hands_on_db relative to your current working directory. No API key is
needed. Re-running updates the example IDs; it does not delete the collection.
"""

from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# A new database path keeps this lesson separate from the module 06 example.
# The path is relative to where you run Python, not the location of this file.
DATABASE_PATH = Path("./chroma_hands_on_db")
COLLECTION_NAME = "handbook_vector_lesson"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main() -> None:
    # STEP 1: Load the model that turns text into numerical vectors.
    # The model may be downloaded from Hugging Face on the first run.
    # Document and query embeddings must use compatible model settings.
    model = SentenceTransformer(MODEL_NAME)

    # STEP 2: Open a local database. PersistentClient keeps data on disk after
    # this program exits. A collection groups records in one embedding space.
    client = chromadb.PersistentClient(path=str(DATABASE_PATH))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,  # We explicitly provide every embedding.
        configuration={"hnsw": {"space": "cosine"}},
    )
    # The configuration applies on creation. If this collection already exists,
    # it is reused; changing this argument does not change its existing metric.
    # Use a new collection when changing the model or distance metric.

    # STEP 3: Prepare small document chunks, unique IDs, and metadata.
    # Metadata is useful for source attribution and restricting searches.
    # These lists must have matching lengths and corresponding positions.
    documents = [
        "RAG retrieves relevant documents before generating an answer.",
        "Vector databases search embeddings to find similar documents.",
        "Chunking divides long documents into smaller passages.",
        "Baking bread requires flour, water, and yeast.",
    ]
    ids = ["rag", "vectors", "chunking", "bread"]
    metadatas = [
        {"topic": "rag", "source": "rag_notes"},
        {"topic": "rag", "source": "vector_notes"},
        {"topic": "rag", "source": "chunking_notes"},
        {"topic": "cooking", "source": "recipe_notes"},
    ]

    # STEP 4: Create document embeddings locally, then store them with text.
    # Normalizing gives nonzero vectors unit length. The model returns an array;
    # Chroma receives ordinary lists of floats via .tolist().
    vectors = model.encode_document(documents, normalize_embeddings=True)
    print(f"Embedding dimensions: {vectors.shape[1]}")
    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=vectors.tolist(),
    )
    # upsert inserts new IDs and updates existing IDs. Providing the newly
    # computed vector along with the text keeps the two in sync on updates.
    print(f"Records in collection: {collection.count()}")

    # STEP 5: Retrieve a known record by ID. get() does not rank by similarity.
    record = collection.get(ids=["vectors"], include=["documents", "metadatas"])
    print("\nRecord retrieved by ID:")
    print(record)

    # STEP 6: Embed a natural-language question in the same vector space.
    question = "How can I find related documents using embeddings?"
    query_vector = model.encode_query(question, normalize_embeddings=True)

    # query_embeddings is a list of query vectors: one query still needs an
    # outer list. n_results requests up to three nearest neighbors.
    results = collection.query(
        query_embeddings=[query_vector.tolist()],
        n_results=3,
        include=["documents", "metadatas", "distances"],
    )

    # Results are grouped by query. Index [0] selects our one query's results.
    # With cosine distance, 0 means the same direction and lower is closer.
    # A distance is not a probability, and a close passage can still be wrong.
    print(f"\nQuestion: {question}")
    for item_id, text, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        print(f"{item_id}: distance={distance:.4f}; source={metadata['source']}")
        print(f"  {text}")

    # STEP 7: Combine vector search with a metadata filter. This restricts
    # candidates to records whose topic is rag; it is not an authorization system.
    filtered = collection.query(
        query_embeddings=[query_vector.tolist()],
        n_results=2,
        where={"topic": "rag"},
        include=["documents", "distances"],
    )
    print("\nFiltered results (topic = rag):")
    for text, distance in zip(filtered["documents"][0], filtered["distances"][0]):
        print(f"  distance={distance:.4f}: {text}")

    # STEP 8: Look up the existing collection again. Re-running this program
    # after it exits also reopens the database at DATABASE_PATH.
    reopened = client.get_collection(COLLECTION_NAME, embedding_function=None)
    print(f"\nReopened collection count: {reopened.count()}")
    print(f"Database directory: {DATABASE_PATH.resolve()}")


if __name__ == "__main__":
    main()
