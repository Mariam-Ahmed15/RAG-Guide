# 04 — Embedding Dimensions: A Deep Dive

## Contents

- [What is an embedding?](#what-is-an-embedding)
- [What is a dimension?](#what-is-a-dimension)
- [How embeddings are created](#how-embeddings-are-created)
- [Dimensions and retrieval](#dimensions-and-retrieval)
- [Try it with Python](#try-it-with-python)
- [Choosing a model](#choosing-a-model)
- [Exercises and references](#exercises-and-references)

## What is an embedding?

An embedding is a list of numbers produced by a model to represent an input in a vector space. For RAG, we typically embed each document chunk and the user's question. A search system compares the question vector with document vectors and retrieves candidates for the language model to read.

Imagine an educational model that maps a text to `[0.2, -0.4, 0.7]`. This is a point in a three-dimensional space. Real text embeddings often have hundreds or more dimensions, so we rely on numerical calculations rather than drawings. The numbers are learned representations: they are not a summary that a person can reliably read back into the original text.

## What is a dimension?

For $v = [v_1, v_2, ..., v_d]$, **$d$ is the embedding dimension**: the number of values in the vector. Each position is a coordinate. Model training gives the coordinates their collective usefulness; individual positions generally should not be labeled as interpretable concepts such as “animals” or “finance.”

The dimension is different from a model's **input token limit**. The token limit concerns how much text the model can process; the dimension is the length of its output vector. A short sentence and a longer paragraph normally produce vectors of the same dimension using the same model, provided the model accepts their inputs. Inputs exceeding the model limit may be truncated.

## How embeddings are created

```mermaid
flowchart LR
    A[Input text] --> B[Tokenizer]
    B --> C[Model computes contextual token representations]
    C --> D[Pooling or other model-specific aggregation]
    D --> E[Optional projection and normalization]
    E --> F[Fixed-length embedding]
```

1. The tokenizer converts text into token IDs and attention masks.
2. The encoder transforms those inputs into numerical representations informed by context.
3. A model-specific pooling method combines token representations into a single vector; some models add projection or normalization.
4. The vector is stored or compared with another compatible vector. Exact architecture and preprocessing depend on the model.

## Dimensions and retrieval

The document and query vectors must have the **same dimension and compatible embedding space**. Equal length alone is insufficient: two unrelated models may assign completely different meanings to coordinates. Use the same model and revision, and follow its documented query and document instructions. Some retrieval models use distinct query and document prompts or encoders designed to work together.

More dimensions are not automatically better. Quality depends on training, domain, text length, and retrieval task; higher dimensionality can increase storage and computation. For $N$ vectors of $d$ float32 values, raw vector storage is roughly $N \times d \times 4$ bytes, excluding metadata, indexes, and database overhead. For example, 1,000 vectors with 384 float32 coordinates occupy 1,536,000 raw bytes. Real storage will differ.

If an embedding model or dimension changes, use a new collection and re-embed the corpus; avoid silently mixing spaces. Truncating vectors arbitrarily is not generally safe: use reduced dimensions only when supported by the specific model and assess the effect on your application.

## Try it with Python

The following runs a local open model, without an API key. The first run downloads model files from Hugging Face and requires internet access; subsequent runs can use the cached files. Install from the existing project directory:

```sh
uv add sentence-transformers
```

Run this complete block in Python:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
texts = [
    "A vector database stores embeddings for search.",
    "Embeddings are used to find related documents.",
    "A recipe describes how to bake bread.",
]
vectors = model.encode(texts, normalize_embeddings=True)
print("Batch shape:", vectors.shape)  # (3, 384) for this model
print("Dimensions:", model.get_embedding_dimension())
print("First five values:", vectors[0][:5])
print("Vector length:", sum(float(x) ** 2 for x in vectors[0]) ** 0.5)
print("Similarity matrix:\n", model.similarity(vectors, vectors))
```

The array shape is `(number of texts, dimensions)`. `normalize_embeddings=True` scales each nonzero vector to length one; it does not change the number of dimensions. For unit vectors, their dot product equals cosine similarity. Values and rankings are model outputs, not guaranteed facts; do not treat the matrix as a probability of correctness. For retrieval-specific models follow their instructions for `encode_query` and `encode_document`.

## Choosing a model

Check language and domain support, input limits, licensing, hosting and data privacy, query/document formatting, and storage requirements. A compatible model must work for both indexed passages and incoming queries. Test relevance on representative questions before relying on it in an application; no results have been measured here.

## Exercises and references

1. If you embed five texts with a 384-dimensional model, what is the shape of the resulting matrix?
2. Why can two 384-dimensional models still be incompatible?
3. Explain the difference between token count and vector dimension. What must change if you switch models?

- [Sentence Transformers usage](https://sbert.net/docs/sentence_transformer/usage/usage.html) and [model API](https://sbert.net/docs/package_reference/sentence_transformer/model.html).
- [LangChain embeddings](https://docs.langchain.com/oss/python/integrations/embeddings).
- [Course: embedding dimensions](https://www.youtube.com/watch?v=mHxLXzYjQRE&t=3665s).
