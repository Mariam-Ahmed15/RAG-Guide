# 06 — Similarity Search with Scores

## Contents

- [What is similarity search?](#what-is-similarity-search)
- [Mathematical foundations](#mathematical-foundations)
- [Distance metrics](#distance-metrics)
- [Choosing a metric](#choosing-a-metric)
- [Hands-on Python file](#hands-on-python-file)
- [Similarity search in Chroma](#similarity-search-in-chroma)
- [Using LangChain](#using-langchain)
- [Thresholds and common mistakes](#thresholds-and-common-mistakes)
- [Exercises and references](#exercises-and-references)

## What is similarity search?

Similarity search embeds a question, compares its vector with indexed document vectors, and returns the nearest candidates. A score describes the relationship between a query and a candidate **according to a specific metric and implementation**. It does not establish that a document answers the question, nor is it a probability that a generated answer is correct.

More generally, similarity search finds items resembling a query item: examples include related documents, movie recommendations, image retrieval, and biometric matching. The representation and metric must suit the task; a text embedding is only one possible representation.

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

## Mathematical foundations

A **vector** is an ordered list of numbers. In geometry, a vector can be pictured as an arrow with direction and length. For $a=(3,4)$ its Euclidean length, or L2 norm, is $\|a\|=\sqrt{3^2+4^2}=5$. More generally, $\|a\|=\sqrt{\sum_i a_i^2}$.

For an angle $\theta$ in a right triangle, $\cos\theta$ is the adjacent side divided by the hypotenuse. Between two nonzero vectors, cosine describes their directional alignment: 1 means the same direction, 0 means perpendicular, and -1 means opposite directions. The **dot product** is $a\cdot b=\sum_i a_i b_i=\|a\|\|b\|\cos\theta$. Geometrically, this multiplies one vector's length by the signed projection of the other onto it.

An embedding is also a vector, but its coordinates are learned features. Do not assume its length means confidence, popularity, or importance: any such interpretation depends on the particular model and its training.

## Distance metrics

For vectors $q$ and $x$:

| Metric | Formula | Interpretation |
| --- | --- | --- |
| Cosine similarity | $\frac{q \cdot x}{\|q\|\|x\|}$ | Directional similarity; larger is closer for nonzero vectors |
| Chroma cosine distance | $1 - \text{cosine similarity}$ | Smaller is closer; 0 represents identical direction |
| Squared L2 distance | $\sum_i(q_i-x_i)^2$ | Smaller means closer in Euclidean space; Chroma `l2` is squared |
| Chroma inner-product distance | $1 - q \cdot x$ | Smaller is closer by this definition; magnitude affects the result |

Cosine similarity is undefined for a zero vector. For normalized nonzero vectors, dot product equals cosine similarity and squared L2 equals $2-2\cos(q,x)$; the rankings agree, although the numbers differ. Without normalization, magnitudes affect L2 and inner product. Chroma uses the distance associated with the collection's configured space; see [configuration](https://docs.trychroma.com/docs/collections/configure).

### Euclidean distance (L2)

**Definition:** Euclidean distance is the straight-line distance between two points. For vectors $a$ and $b$, it is $d(a,b)=\sqrt{\sum_i(a_i-b_i)^2}$. A distance of zero means the vectors are identical; larger values mean they are farther apart. Both direction and magnitude affect the result. Use it when geometric separation and scale are meaningful. Chroma's `l2` setting returns the **squared** distance, so it omits the square root; the ordering is the same, but the numbers differ.

### Dot product (inner product)

**Definition:** The dot product multiplies corresponding vector components and adds them: $a\cdot b=\sum_i a_i b_i$. It reflects both direction and magnitude. When searching for maximum inner product, a larger result ranks higher, but vector lengths can affect that ranking. It is useful when an embedding model was trained for inner-product retrieval. Some systems return a distance derived from the dot product instead, so check the API's definition.

### Cosine similarity and cosine distance

**Definition:** Cosine similarity measures directional alignment: $\cos(a,b)=\frac{a\cdot b}{\|a\|\|b\|}$ for nonzero vectors. Values range from -1 to 1; a larger value indicates a smaller angle. Cosine distance is $1-\cos(a,b)$, so a smaller value indicates closer directions. Cosine ignores positive changes in vector scale. It is common for semantic search when the embedding model recommends it, though similarity alone does not guarantee that a passage answers a question.

### Normalization

**Definition:** L2 normalization divides a nonzero vector by its length, producing a unit vector. For unit vectors, the dot product equals cosine similarity. Normalize only when compatible with the model and retrieval task: removing magnitude can discard information a model was trained to use.

### Worked example

Let $a=(3,4)$ and $b=(0,4)$. Their lengths are 5 and 4. Their dot product is $3(0)+4(4)=16$, so cosine similarity is $16/(5\cdot4)=0.8$, and cosine distance is $0.2$. Euclidean distance is $\sqrt{(3-0)^2+(4-4)^2}=3$; **squared** Euclidean distance is 9. These are hand-calculated illustrations, not results from an embedding model.

To normalize $a$, divide each coordinate by its norm: $a/\|a\|=(0.6,0.8)$. The normalized $b$ is $(0,1)$; their dot product is $0.8$, the same as the cosine similarity. Positive scaling of a nonzero vector leaves cosine unchanged; negative scaling reverses its direction and changes the sign.

Raw dot product is a similarity: higher values rank closer when maximum inner product is the objective. Negating it creates a distance-like ranking value where **smaller** is closer. Chroma instead reports inner-product distance as $1-a\cdot b$; it has the same ordering as the negative dot product but different values. Neither transformation makes it a probability or necessarily a mathematical metric.

## Choosing a metric

| Metric | What matters | Typical consideration |
| --- | --- | --- |
| Euclidean / squared L2 | Direction and magnitude | Useful when geometric separation and scale matter; Chroma reports squared L2. |
| Dot product | Direction and magnitude | Useful when the embedding model is trained for maximum inner product; inspect how magnitude is used. |
| Cosine | Direction, ignoring positive scale | Common for semantic embeddings when the model recommends cosine. |

Follow the embedding model's recommended metric and preprocessing. Normalization can make dot product equivalent to cosine for nonzero vectors, but it can discard meaningful magnitude when a model relies on it. In high-dimensional spaces distance distributions can become less discriminative; no metric universally fixes this, so assess retrieval on representative data. Similarity and distance thresholds depend on the model, metric, and data.

## Hands-on Python file

Run [similarity_search.py](similarity_search.py) from the repository root. It builds a temporary in-memory Chroma collection with LangChain and prints documents and cosine distances. No database files or API keys are required. The local embedding model is downloaded on first use, requiring network access.

```sh
uv add langchain-chroma langchain-huggingface sentence-transformers
uv run python "Handbook/06-Similarity-Search-With-Scores/similarity_search.py"
```

The script is standalone; it does not need module 05's persisted database. It shows both ordinary similarity search and search with scores, plus a metadata-filtered search. Read the comments to follow the indexing and query steps.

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
