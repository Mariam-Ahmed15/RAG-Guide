# 06 — Similarity Search with Scores

## Contents

- [What does a score mean?](#what-does-a-score-mean)
- [Distance metrics](#distance-metrics)
- [Similarity search in Chroma](#similarity-search-in-chroma)
- [Using LangChain](#using-langchain)
- [Thresholds and common mistakes](#thresholds-and-common-mistakes)
- [Exercises and references](#exercises-and-references)

## What does a score mean?

Similarity search embeds a question, compares its vector with indexed document vectors, and returns the nearest candidates. A score describes the relationship between a query and a candidate **according to a specific metric and implementation**. It does not establish that a document answers the question, nor is it a probability that a generated answer is correct.

Some APIs return **similarity**, where higher is better. Others return **distance**, where lower is better. Do not infer direction from a method named “with score”; inspect the implementation's documentation and the collection metric.

```mermaid
flowchart LR
    Q[Question] --> E[Embed query]
    D[Indexed document vectors] --> S[Compare vectors]
    E --> S
    S --> R[Rank candidates by metric]
    R --> F[Optional threshold and metadata filters]
    F --> C[Context for generation]
```

## Distance metrics

For vectors $q$ and $x$:

| Metric | Formula | Interpretation |
| --- | --- | --- |
| Cosine similarity | $\frac{q \cdot x}{\|q\|\|x\|}$ | Directional similarity; larger is closer for nonzero vectors |
| Chroma cosine distance | $1 - \text{cosine similarity}$ | Smaller is closer; 0 represents identical direction |
| Squared L2 distance | $\sum_i(q_i-x_i)^2$ | Smaller means closer in Euclidean space; Chroma `l2` is squared |
| Chroma inner-product distance | $1 - q \cdot x$ | Smaller is closer by this definition; magnitude affects the result |

Cosine similarity is undefined for a zero vector. For normalized nonzero vectors, dot product equals cosine similarity and squared L2 equals $2-2\cos(q,x)$; the rankings agree, although the numbers differ. Without normalization, magnitudes affect L2 and inner product. Chroma uses the distance associated with the collection's configured space; see [configuration](https://docs.trychroma.com/docs/collections/configure).

This dependency-free numerical example illustrates the formulas, not semantic embeddings:

```python
from math import sqrt

def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("Vectors must have the same dimension")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sqrt(sum(x * x for x in a))
    norm_b = sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        raise ValueError("Cosine is undefined for zero vectors")
    return dot / (norm_a * norm_b)

query = [1.0, 0.0]
candidate = [1.0, 1.0]
similarity = cosine(query, candidate)
print(f"cosine similarity: {similarity:.3f}")  # approximately 0.707
print(f"cosine distance: {1 - similarity:.3f}")  # approximately 0.293
```

## Similarity search in Chroma

First run the Python walkthrough in [module 05](../05-Chroma-Vector-Database/README.md). From the same working directory, run this complete block. It reuses the same local collection and embedding model; the model may need an initial download.

```python
import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="./chroma_hands_on_db")
collection = client.get_collection("handbook_vector_lesson", embedding_function=None)
query = model.encode_query("How can I find similar documents?", normalize_embeddings=True)
result = collection.query(
    query_embeddings=[query.tolist()],
    n_results=3,
    include=["documents", "metadatas", "distances"],
)

for text, metadata, distance in zip(
    result["documents"][0], result["metadatas"][0], result["distances"][0]
):
    print(f"distance={distance:.4f} | topic={metadata['topic']} | {text}")
```

The collection was explicitly created with cosine distance. A lower value indicates a closer vector under this metric. Query results are nested by input query; `[0]` selects this single query. `n_results=3` is a request for three nearest neighbors, not a guarantee that all three are relevant. For cosine, converting `distance` to `1 - distance` gives cosine similarity; that conversion is **not** correct for an L2 collection.

## Using LangChain

This standalone example uses LangChain's maintained Chroma integration and a local Hugging Face embedding model. Install the dependencies in the uv project:

```sh
uv add langchain-chroma langchain-huggingface sentence-transformers
```

It uses a fresh in-memory collection, so it does not read or modify module 05's database. The first run requires internet access for the model download; there is no API key.

```python
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True},
)
store = Chroma(
    collection_name="score_demo",
    embedding_function=embeddings,
    collection_configuration={"hnsw": {"space": "cosine"}},
)
store.add_documents(
    documents=[
        Document(page_content="Chroma stores vectors for similarity search.",
                 metadata={"source": "vectors"}),
        Document(page_content="Bread can be made with flour and water.",
                 metadata={"source": "food"}),
    ],
    ids=["vectors", "food"],
)

results = store.similarity_search_with_score("How are embeddings searched?", k=2)
for document, distance in results:
    print(f"distance={distance:.4f} | {document.metadata['source']} | {document.page_content}")
```

For this Chroma integration, `similarity_search_with_score` returns document–**distance** pairs, so lower is closer. The explicitly configured metric determines those distances. Other LangChain APIs, including relevance-score methods, may transform scores and have different direction or range; check the particular method and version. LangChain handles text-to-vector conversion through `embedding_function` here, unlike the explicit-vector Chroma example above.

## Thresholds and common mistakes

A threshold filters weak candidates, but a number suitable for one model, corpus, metric, or query distribution may not work elsewhere. For cosine distance, a hypothetical rule is `distance <= threshold`; for a similarity score the inequality generally reverses. Select any threshold using labeled examples relevant to your application, inspect both false positives and false negatives, and plan for an empty result. No threshold in this guide is presented as a measured recommendation.

Common mistakes include treating a distance as a confidence percentage, comparing numbers across different metrics, mixing model spaces, assuming the top result is necessarily relevant, and ignoring missing evidence. Approximate nearest-neighbor indexes may not always return the exact nearest candidates. Store source metadata and verify whether retrieved text actually supports the answer.

## Exercises and references

1. If cosine distances are 0.1 and 0.4, which vector is closer? Is either automatically correct evidence?
2. Explain why `k=3` can return irrelevant results even if the search works correctly.
3. Write a conditional for a hypothetical maximum cosine distance and explain what the application should do when nothing passes it.
4. Why should thresholds be reconsidered when changing the embedding model or collection metric?

- [Chroma collection distances](https://docs.trychroma.com/docs/collections/configure) and [query API](https://docs.trychroma.com/docs/querying-collections/query-and-get).
- [LangChain Chroma integration](https://docs.langchain.com/oss/python/integrations/vectorstores/chroma).
- [LangChain Hugging Face embeddings](https://docs.langchain.com/oss/python/integrations/text_embedding/huggingfacehub).
- [Primary course](https://www.youtube.com/watch?v=mHxLXzYjQRE).
