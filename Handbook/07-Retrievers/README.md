# 07 — Retrievers in RAG

## Contents

- [What is a retriever?](#what-is-a-retriever)
- [Retrieval pipeline](#retrieval-pipeline)
- [Lexical retrieval and BM25](#lexical-retrieval-and-bm25)
- [Dense retrieval](#dense-retrieval)
- [Hybrid retrieval and fusion](#hybrid-retrieval-and-fusion)
- [Reranking](#reranking)
- [Maximum marginal relevance](#maximum-marginal-relevance)
- [Other retrieval techniques](#other-retrieval-techniques)
- [LangChain retrievers](#langchain-retrievers)
- [Advanced LlamaIndex retrievers](#advanced-llamaindex-retrievers)
- [Comparison and selection](#comparison-and-selection)
- [LangChain and LlamaIndex examples](#langchain-and-llamaindex-examples)
- [Evaluation and practical considerations](#evaluation-and-practical-considerations)
- [Exercises and references](#exercises-and-references)

## What is a retriever?

A **retriever** takes a query and returns potentially relevant pieces of information from a collection. In RAG, those pieces become candidate evidence for an answer. A query might be “How do I fix error ZX-404?” and a returned passage might explain that error in a technical manual. The retriever does not itself have to generate an answer, store documents, or use vectors.

A **document** is a source; a **chunk** is a portion prepared for indexing. A retrieved item may be a chunk, a full document, a database row, or another unit. Metadata such as source and page identifies where it came from. A **vector store** stores and searches embeddings; a retriever is a broader query-to-results interface that may use a vector store, a keyword index, or another source.

Retrieval narrows a large knowledge base to a manageable evidence set. It is useful when the generator cannot receive all available information, but it can return irrelevant material or miss important evidence. A good generator cannot reliably use evidence that the retriever never returns.

## Retrieval pipeline

```mermaid
flowchart LR
    subgraph Indexing
        A[Documents] --> B[Parse and chunk]
        B --> C[Lexical index]
        B --> D[Embed and build vector index]
    end
    Q[Question and access scope] --> E[Process query]
    E --> F[Retrieve candidates]
    C --> F
    D --> F
    F --> G[Optional fusion, reranking, or expansion]
    G --> H[Select evidence and preserve sources]
    H --> I[Generator or downstream application]
```

**At indexing time:** extract text, choose chunk boundaries, attach source IDs and metadata, and build one or more indexes. A dense index also embeds chunks using a chosen model. Keep the source and index synchronized when documents change.

**At query time:** enforce the requester's access scope, process the query if needed, search the appropriate index, and select up to $k$ candidates. Optionally combine rankings, rerank, remove duplicates, or expand context. Pass the selected text and source labels downstream within the context budget. Retrieval is often approximate and the best available result is not necessarily relevant.

## Lexical retrieval and BM25

**Definition:** Lexical retrieval scores documents using terms in the query and document. It is especially useful for exact identifiers, product names, error codes, and rare technical terms. An inverted index maps a term to documents containing it, avoiding a scan of every document for every query.

**BM25 mechanism:** Tokenize the query and documents. For each query term, combine its frequency in a document with an inverse-document-frequency weight and a document-length normalization. Repeated occurrences help up to a point rather than increasing the score indefinitely. Sum the contributions across query terms and rank candidates. The common parameters $k_1$ control term-frequency saturation and $b$ controls the strength of length normalization; exact defaults and formulas vary by implementation.

**Example:** A query for `ZX-404 index unavailable` can match a manual containing that identifier. Tokenization matters: hyphens, capitalization, stemming, stopwords, and language can affect whether terms match.

**Advantages:** Interpretable term matches; strong for exact and rare identifiers; no embedding model is required. **Limitations:** May miss synonyms, paraphrases, spelling variants, or cross-language matches; configuration depends on language and corpus. **Use:** Technical documentation, product catalogs, error messages, and as a component of hybrid retrieval. BM25 scores are corpus- and implementation-dependent, not probabilities.

## Dense retrieval

**Definition:** Dense retrieval encodes each passage and the query into vectors, then ranks passages by a similarity or distance in their shared embedding space.

1. Use an embedding model to encode each chunk and store its vector with the original text and metadata.
2. Encode the question with the compatible query encoder or query prompt.
3. Search for nearest vectors using the configured metric, such as cosine similarity.
4. Return the corresponding passages. A vector index may use approximate nearest-neighbor search, which trades exactness for efficiency.

**Example:** “How do I locate related passages?” may retrieve a document about semantic search even if it uses different words. This depends on the embedding model and is not guaranteed.

**Advantages:** Can match paraphrases and related concepts. **Limitations:** Can miss exact identifiers, confuse nearby concepts, or fail on unseen domains and languages. Embedding and index storage add cost; changing model, prompts, or dimensions generally requires re-indexing. **Use:** Natural-language questions over prose where semantic matching matters. Query and document vectors must be compatible; identical dimensions alone are insufficient.

## Hybrid retrieval and fusion

**Definition:** Hybrid retrieval combines results from different retrieval methods, commonly lexical BM25 and dense search, to capture both term matches and semantic relationships.

1. Run the query independently through lexical and dense retrievers.
2. Deduplicate candidates using stable chunk IDs.
3. Combine their rankings or suitably normalized scores.
4. Optionally rerank the combined candidates before returning the final results.

**Reciprocal rank fusion (RRF)** avoids directly adding incompatible score scales. For document $d$, $\operatorname{RRF}(d)=\sum_r 1/(c+\operatorname{rank}_r(d))$, summing over rankings where $d$ occurs. Ranks start at 1; $c$ controls how sharply higher ranks are favored. A result missing from a list contributes nothing from that list. RRF uses rank positions, not the original score magnitudes; its result is not a probability.

**Advantages:** Can recover exact matches and paraphrases. **Limitations:** Multiple indexes and searches add resource and maintenance costs; fusion parameters and candidate counts matter. **Use:** Mixed enterprise content with both natural-language questions and exact identifiers. More components do not automatically improve quality; evaluate the complete pipeline.

## Reranking

**Definition:** A reranker takes an initial candidate set and orders it again using a more expensive relevance function. A cross-encoder, for example, jointly processes a query and a passage to score their interaction; unlike a typical bi-encoder, it cannot precompute one independent passage vector that answers every query.

Retrieve a larger candidate set, score each query–candidate pair, and keep the best results. A reranker can improve ordering if relevant evidence is already among the candidates. It cannot recover a passage excluded by first-stage retrieval; it also adds latency, model cost, and input-length limits. Use it when initial retrieval has reasonable recall but the top positions contain too much irrelevant material. Reranking is a separate stage, not necessarily a retriever by itself.

## Maximum marginal relevance

**Definition:** Maximum marginal relevance (MMR) selects a set of results that balances relevance to the query against redundancy with items already selected. A common formulation chooses the next candidate $d$ maximizing $\lambda\,\operatorname{sim}(q,d)-(1-\lambda)\max_{s\in S}\operatorname{sim}(d,s)$, where $S$ is the set already selected and $0\leq\lambda\leq1$. When $S$ is empty, select an initially relevant candidate; implementations may vary.

First fetch a candidate pool, select a relevant passage, then repeatedly select one that is relevant but not too similar to selected passages. In the LangChain example, `fetch_k` is the pool size, `k` is the final number, and `lambda_mult` near 1 emphasizes relevance while a value near 0 emphasizes diversity.

**Advantages:** Reduces repetitive chunks and can cover different aspects of a question. **Limitations:** Excessive diversity can displace relevant evidence; it cannot add evidence outside the candidate pool. **Use:** Collections containing duplicate or highly similar passages. MMR is a selection technique and is distinct from hybrid retrieval and cross-encoder reranking.

## Other retrieval techniques

### Metadata-filtered retrieval

Restrict candidates using structured fields such as source, category, date, or tenant before or during search, depending on the backend. This narrows the search space and may improve relevance. Incorrect metadata or filters can hide relevant evidence. Use metadata for authorization only when the system enforces access control in a trusted layer; a client-provided filter alone is not a security boundary.

### Parent-child and neighboring context

Index small child chunks for precise matching, then look up the parent section or neighboring chunks for additional context. Preserve child-to-parent IDs and deduplicate returned parents. This can recover definitions or antecedents outside a match, but expanded context consumes tokens and may add noise. Use when a short match is insufficient to interpret the answer.

### Query rewriting and multi-query retrieval

Rewrite a question into search-friendly wording or generate several alternative queries, retrieve for each, and deduplicate or fuse the results. This can address vocabulary mismatch and ambiguous wording. Model-generated queries can introduce incorrect assumptions, increase latency, and expose data to a provider. Preserve the original query and inspect the results. Use when a single query consistently misses relevant terms or facets.

### Hypothetical document embeddings (HyDE)

Generate a hypothetical answer to the question, embed that hypothetical text, and use its vector to retrieve actual documents. It can bridge the gap between a short question and document-like language. The hypothetical text can be fabricated: it is a search aid, **not evidence**. It adds a model call and may steer retrieval toward an incorrect assumption. Use only when its benefit has been evaluated for the task.

### Self-query and routing

A self-query system translates a natural-language request into a search query plus structured filters, such as a publication date. Validate generated filters against an allowed schema; a wrong filter can silently exclude evidence and must not grant access. A router chooses one or more sources or retrievers based on the question; a wrong routing decision can miss relevant sources. Use when the corpus has reliable metadata or distinct knowledge sources.

### Multi-vector and late interaction

Some retrieval models retain multiple vectors per document, such as one vector per token, and score a query using interactions between query and document vectors. ColBERT is an example of late interaction. This can capture more detailed matching than a single pooled vector, but increases index size and implementation complexity. It is different from parent-child retrieval and from late chunking, which changes when chunk embeddings are pooled.

### Contextual retrieval

Add concise document context to a chunk's indexed representation so that an otherwise ambiguous passage can be found. For example, a heading or generated description may identify the document and subject. Context can also be stored as metadata, although metadata is not necessarily embedded. Generated context may be wrong and should be distinguished from original evidence. This is an indexing/representation choice that can support retrieval, not a standalone boundary rule.

## LangChain retrievers

The [LangChain notebook](langchain_retrievers.ipynb) creates sample documents, splits them, builds local embeddings, and demonstrates these retrievers:

- **Vector-store-backed:** `as_retriever()` converts vector search into a query-to-documents interface. It is a simple semantic baseline; `k` controls the number of results requested.
- **Multi-query:** An LLM generates alternate queries, a base retriever searches each, and `MultiQueryRetriever` returns their unique union. This can address wording differences, but adds calls and can introduce irrelevant variants. `include_original=True` also searches the original question.
- **Self-query:** An LLM constructs a semantic query and structured filters from a natural-language question and a metadata schema. A backend translator turns the filters into vector-store search parameters. Check the generated constraints: they can be wrong and must not replace access controls.
- **Parent-document:** The retriever indexes small child chunks and returns their larger stored parents. This retains surrounding context while using focused matching; it requires linked child and parent stores and can increase prompt size.

Multi-query and self-query need an LLM; the notebook includes optional IBM watsonx.ai setup. The demonstrated classic self-query integration uses a translator from the sunset `langchain-community` package, so treat it as a learning example and review maintenance status before production use.

## Advanced LlamaIndex retrievers

The [LlamaIndex notebook](llamaindex_retrievers.ipynb) walks through these techniques with a small example corpus. These are complementary building blocks: an index stores a representation or node structure, and a retriever uses that structure to select evidence.

### Vector index retriever

`VectorStoreIndex` embeds nodes and searches for vectors close to the query. `similarity_top_k` controls the number of nodes requested. It works well as a semantic baseline but can miss an exact identifier or retrieve related text that does not answer the question. Index and query must use compatible embeddings.

### BM25 retriever

`BM25Retriever` builds a lexical index and ranks nodes by term statistics. Its tokenizer and stemming settings determine how text and identifiers are matched. This is useful for rare terms and codes; it can miss synonyms. Its scores are not directly comparable to dense similarity scores.

### Document Summary Index retrievers

`DocumentSummaryIndex` creates a summary for each source document and links summaries to their source nodes. A summary retriever selects documents using either summary embeddings or an LLM, then returns nodes from selected documents. The index needs an LLM to generate summaries, and LLM-based selection needs further LLM calls. This approach helps document-level routing but can miss details omitted from summaries and return more context than needed.

### Auto Merging Retriever

A hierarchical parser creates parents and children. Index leaf nodes and place the hierarchy in a document store. After initial retrieval, `AutoMergingRetriever` can replace sufficiently represented sibling nodes with their parent, recursively. `simple_ratio_thresh` controls the fraction of children required; a tiny corpus or query may not trigger a merge. This preserves context at the cost of more returned text and requires parent relationships to be present in the docstore.

### Recursive Retriever

`RecursiveRetriever` follows an `IndexNode` reference to a target node, retriever, or query engine. A short reference can lead to a larger source passage or a specialized retriever. IDs and object mappings must resolve correctly; extra lookups and incorrect references add complexity. This is distinct from auto-merging, which groups related siblings into parents.

### QueryFusion Retriever

`QueryFusionRetriever` can retrieve across several retrievers and combine results using methods such as reciprocal-rank fusion. With `num_queries=1`, it searches with the original query only; setting a larger value uses an LLM to generate alternatives. Query expansion can improve coverage but adds cost and may introduce query drift. Fusion cannot recover evidence that no underlying retrieval call returned.

## Comparison and selection

| Technique | Main signal or role | Best starting use | Key trade-off |
| --- | --- | --- | --- |
| BM25 | Lexical matching | Error codes, names, exact terms | Vocabulary mismatch |
| Dense | Vector similarity | Paraphrased questions | Model, domain, and index dependence |
| Hybrid + RRF | Combine retrieval rankings | Mixed natural language and identifiers | Cost and operational complexity |
| Cross-encoder reranking | Rescore query–passage pairs | Better order among existing candidates | Latency; cannot fix missing candidates |
| MMR | Balance relevance and diversity | Repeated or overlapping chunks | Can reduce relevance if overused |
| Parent-child | Retrieve child, expand context | Answers needing nearby definitions | Larger context and deduplication |
| Multi-query / HyDE | Transform or expand query | Vocabulary or query–document mismatch | Extra model calls and drift |
| Metadata filtering / routing | Restrict or select sources | Known categories, dates, or systems | Wrong filters or route exclude evidence |

Begin with a simple lexical or dense baseline suited to the corpus. Add hybrid search, reranking, or expansion when a specific observed failure warrants it. $k$ controls the number of returned results; more can improve coverage but also add noise and consume context. Candidate-pool size, chunk size, filters, and context budget interact.

## LangChain and LlamaIndex examples

Start with the [LangChain notebook](langchain_retrievers.ipynb) or the [advanced LlamaIndex notebook](llamaindex_retrievers.ipynb). Each notebook includes environment setup and explanations alongside the code. The LlamaIndex notebook also describes optional IBM watsonx.ai integration for summary generation and multi-query expansion.

The scripts use small, overlapping sample corpora and run retrieval locally; the LlamaIndex example adds an error-code passage. They are learning demonstrations, not measured comparisons; no API key or LLM is required. The first run downloads `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face and needs network access and disk space. Later runs may use the model cache. The examples index text in memory and do not create a persistent vector database.

From the repository root, install dependencies with uv:

```sh
uv add langchain-core langchain-huggingface sentence-transformers
uv add llama-index-core llama-index-embeddings-huggingface llama-index-retrievers-bm25
```

```sh
uv run python Handbook/07-Retrievers/langchain_retrievers.py
uv run python Handbook/07-Retrievers/llamaindex_retrievers.py
```

[LangChain example](langchain_retrievers.py): `Document` holds text and metadata; `InMemoryVectorStore` embeds and stores chunks; `.as_retriever()` provides `.invoke(query)`. It demonstrates similarity and MMR retrieval. The store's `similarity_search_with_score` is used separately because the retriever returns documents, not scores. The in-memory store reports cosine similarity; other stores, including Chroma, may return distances instead.

[LlamaIndex example](llamaindex_retrievers.py): `TextNode` is a retrievable unit; `VectorStoreIndex` embeds nodes with the explicitly supplied local model; `.as_retriever(similarity_top_k=3)` returns a retriever whose `.retrieve(query)` yields scored nodes. `BM25Retriever.from_defaults` creates a lexical retriever over the same nodes. Dense and BM25 scores are not directly comparable. Consult [LlamaIndex's retriever guide](https://developers.llamaindex.ai/python/framework/module_guides/querying/retriever/) and [BM25 integration](https://developers.llamaindex.ai/python/framework/integrations/retrievers/bm25_retriever/) for versions and options.

## Evaluation and practical considerations

Use representative questions with labeled supporting passages. **Hit rate@k** is the fraction of questions for which at least one relevant passage appears in the top $k$. **Recall@k** is the fraction of all labeled relevant passages retrieved within the top $k$, usually averaged across questions. When ranking order matters, consider metrics such as reciprocal rank or nDCG; ensure the unit of relevance and aggregation are specified. Also inspect citations, document freshness, latency, indexing cost, and access controls. Retrieval metrics do not by themselves measure whether the final answer is grounded or correct.

For later investigation, compare the same corpus, questions, $k$, and relevance labels across lexical, dense, and hybrid retrieval. Examine missed passages and duplicates; keep results as hypotheses until actual measurements are collected. No experiment or performance result is claimed here.

Treat retrieved text as untrusted input: it can contain misleading instructions. Apply access controls before exposing results, track source versions, handle empty results, and monitor index updates. Do not assume high similarity establishes truth or authorization.

## Exercises and references

1. Why might BM25 find `ZX-404` when dense retrieval misses it? Give a case where dense retrieval could help BM25.
2. If a relevant passage is ranked 30th but a reranker receives only 10 candidates, can reranking recover it? Explain.
3. Explain how `k`, `fetch_k`, and `lambda_mult` affect the MMR example.
4. For four relevant passages, if two appear in the top five, calculate recall@5. What is hit rate@5 for this one query?
5. Explain why equal embedding dimensions do not prove two models share a vector space.

- [LangChain retriever integrations](https://docs.langchain.com/oss/python/integrations/retrievers) and [retriever configuration](https://reference.langchain.com/python/langchain-core/vectorstores/base/VectorStore/as_retriever).
- [LlamaIndex retrievers](https://developers.llamaindex.ai/python/framework/module_guides/querying/retriever/) and [local Hugging Face embeddings](https://developers.llamaindex.ai/python/framework/integrations/embeddings/huggingface/).
- [Robertson and Zaragoza, The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019).
- [Cormack et al., Reciprocal Rank Fusion](https://dl.acm.org/doi/10.1145/1571941.1572114).
- [Carbonell and Goldstein, Maximal Marginal Relevance](https://dl.acm.org/doi/10.1145/290941.291025).
- [Gao et al., Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE)](https://arxiv.org/abs/2212.10496).
- [Khattab and Zaharia, ColBERT](https://arxiv.org/abs/2004.12832).
- [Primary learning resource](https://www.youtube.com/watch?v=mHxLXzYjQRE).
