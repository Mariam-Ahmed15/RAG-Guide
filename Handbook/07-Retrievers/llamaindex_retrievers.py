"""Learn dense and BM25 retrieval using LlamaIndex.

Run from the repository root:
    uv add llama-index-core llama-index-embeddings-huggingface llama-index-retrievers-bm25
    uv run python Handbook/07-Retrievers/llamaindex_retrievers.py

The dense retriever downloads a public embedding model on first use. No API key,
LLM, database server, or generated answer is required. Results may vary.
"""

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.retrievers.bm25 import BM25Retriever


def show_results(title: str, results: list) -> None:
    """Display each returned node, its source metadata, and its score."""
    print(f"\n{title}")
    if not results:
        print("  No nodes returned.")
    for rank, result in enumerate(results, start=1):
        # A score can be None for some retrievers. Scores from different
        # retrieval methods use different scales and must not be compared.
        score = "not provided" if result.score is None else f"{result.score:.4f}"
        print(f"  {rank}. [{result.node.metadata['source']}] score={score}")
        print(f"     {result.node.text}")


def main() -> None:
    # TextNode is the retrievable unit. Stable IDs and metadata let us identify
    # the same source across retrievers; a real corpus needs parsing/chunking.
    nodes = [
        TextNode(id_="rag", text="RAG retrieves passages before generating an answer.", metadata={"source": "rag"}),
        TextNode(id_="dense", text="Dense retrieval uses embeddings to find semantically related text.", metadata={"source": "dense"}),
        TextNode(id_="vectors", text="Vector search compares query and document embeddings.", metadata={"source": "vectors"}),
        TextNode(id_="bm25", text="BM25 ranks documents using query term matches and document statistics.", metadata={"source": "bm25"}),
        TextNode(id_="error", text="Error code ZX-404 means the index is unavailable.", metadata={"source": "error-manual"}),
        TextNode(id_="bread", text="Sourdough bread rises with a fermented starter.", metadata={"source": "bread"}),
    ]

    # Build a dense index explicitly using local embeddings. Passing the model
    # to the index avoids depending on a default hosted embeddings provider.
    embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    index = VectorStoreIndex(nodes=nodes, embed_model=embed_model)
    dense = index.as_retriever(similarity_top_k=3)
    show_results("Dense retriever", dense.retrieve("How do embeddings find related passages?"))

    # BM25 builds a lexical index from the SAME nodes. It uses matching terms
    # and corpus statistics, not embeddings. It is often useful for identifiers.
    bm25 = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=3)
    show_results("BM25 retriever", bm25.retrieve("ZX-404 index unavailable"))

    # These demonstrations issue different questions to illustrate each method;
    # they do not measure which retriever performs better. Try the same query on
    # both. Do not add BM25 scores to dense scores without a fusion strategy.


if __name__ == "__main__":
    main()
