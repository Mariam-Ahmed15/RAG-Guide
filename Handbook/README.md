# RAG Engineering Handbook

A personal technical handbook for learning, revising, and applying retrieval-augmented generation (RAG). It explains the ideas behind RAG and follows them through to small, readable Python examples suitable for future projects and interview preparation.

## Learning objectives

- Explain how indexing, retrieval, and generation fit together and where they fail.
- Select document loaders and preserve useful provenance.
- Choose and reason about chunk boundaries, contextual representations, and retrieval units.
- Develop the vocabulary and engineering judgment needed to build grounded AI systems.

## Roadmap and structure

```text
RAG-Engineering Handbook/
├── README.md
├── AGENTS.md
├── 01-RAG-Fundamentals/README.md
├── 02-Document-Loading-and-Processing/README.md
├── 03-Chunking-Strategies/README.md
├── 04-Embedding-Dimensions/README.md
├── 05-Chroma-Vector-Database/README.md
├── 06-Similarity-Search-With-Scores/README.md
└── 07-Retrievers/README.md
```

1. [RAG Fundamentals](01-RAG-Fundamentals/README.md): architecture, trade-offs, and an end-to-end example.
2. [Document Loading and Processing](02-Document-Loading-and-Processing/README.md): extracting usable text and metadata.
3. [Chunking Strategies](03-Chunking-Strategies/README.md): boundaries, context, and retrieval representations.
4. [Embedding Dimensions](04-Embedding-Dimensions/README.md): vector representations and dimensionality.
5. [Chroma Vector Database](05-Chroma-Vector-Database/README.md): build and query a local persistent collection.
6. [Similarity Search with Scores](06-Similarity-Search-With-Scores/README.md): interpret distances and apply score-based filtering.
7. [Retrievers](07-Retrievers/README.md): retrieval strategies, LangChain, and LlamaIndex.

## Technologies

Python and [uv](https://docs.astral.sh/uv/), LangChain, embedding models, vector stores, and document parsers. Examples identify external services, credentials, and optional dependencies where relevant. Run the `uv add` commands from a Python project initialized with `uv init`; packages can change, so consult the linked official documentation.

## Learning resource

The [primary course](https://www.youtube.com/watch?v=mHxLXzYjQRE) guides the learning journey. The modules also cite official documentation and original research; inclusion here does not imply a topic is covered by that course.

## Status

Initial educational documentation. Examples are illustrative, not production systems, and no benchmarks or experimental results are reported.
