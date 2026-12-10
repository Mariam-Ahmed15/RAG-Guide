# 05 — Hands-on: Create a Chroma Vector Database

## Contents

- [Vector databases and Chroma](#vector-databases-and-chroma)
- [How a vector database works](#how-a-vector-database-works)
- [Vector databases and traditional databases](#vector-databases-and-traditional-databases)
- [Types of vector databases](#types-of-vector-databases)
- [Hands-on Python walkthrough](#hands-on-python-walkthrough)
- [Understand the code](#understand-the-code)
- [Exercises and references](#exercises-and-references)

## Vector databases and Chroma

A vector database stores vectors together with identifiers and often text and metadata, then retrieves candidates close to a query vector. Chroma organizes records into **collections**. A collection has an index configuration, including a distance metric, and its vectors must have compatible dimensions. A vector database retrieves evidence; it does not itself generate a grounded answer.

An embedding model converts a document or query into a list of numbers representing features learned by that model. A vector database compares these numerical representations to find potentially relevant content, even when the query and document use different words. For example, a question about “finding related documents” can be close to a passage about “similarity search.” This is a possibility determined by the model, not a guarantee of relevance.

```mermaid
flowchart LR
    D[Text chunks] --> E[Embedding model]
    E --> C[(Chroma collection)]
    Q[Question] --> EQ[Same embedding model]
    EQ --> S[Nearest-neighbor search]
    C --> S
    S --> R[IDs, text, metadata and distances]
```

## How a vector database works

1. **Prepare the data:** Load documents, clean them, and split long documents into meaningful chunks.
2. **Create embeddings:** Apply an embedding model to each chunk. Keep the source, page, and other metadata alongside each chunk.
3. **Store and index:** Insert the vectors and their IDs into a collection. A vector index organizes them to support nearest-neighbor searches.
4. **Search:** Embed the user's question with a compatible query encoder, then retrieve the nearest vectors using a metric such as cosine distance.
5. **Use the results:** Return the associated source text and metadata; a RAG application can provide these passages to a language model as evidence.

Many systems use **approximate nearest neighbor (ANN)** indexes to reduce search work. ANN can trade exactness for efficiency: the results are not guaranteed to be the mathematically closest vectors. For example, local single-node Chroma uses a graph-based HNSW index. The useful trade-off depends on the chosen configuration and data. See [Chroma's index documentation](https://docs.trychroma.com/docs/collections/configure).

## Vector databases and traditional databases

A traditional relational database such as PostgreSQL typically stores records in tables and answers exact, range, aggregation, and join queries using SQL. A vector database specializes in organizing and searching numerical vectors by distance. Both may also store metadata and support filters; modern relational databases can add vector search capabilities.

| Aspect | Traditional relational database | Vector database |
| --- | --- | --- |
| Typical data | Rows with columns such as customer ID, date, and price | Embeddings with IDs, often accompanied by text and metadata |
| Typical question | “Which orders have customer ID 42?” | “Which passages are closest to this question's embedding?” |
| Matching | Equality, ranges, joins, or full-text methods | Nearest neighbors using a vector distance or similarity metric |
| Result | Records satisfying explicit conditions | Ranked candidates based on vector proximity, often with filters |
| Indexes | For example, B-tree indexes for values and ranges | For example, ANN indexes such as HNSW |
| Main concern | Data integrity, relationships, and transactional queries | Relevant retrieval, compatible embeddings, and search performance |

These capabilities overlap: PostgreSQL with [pgvector](https://github.com/pgvector/pgvector) can combine SQL and vector search, while vector databases can support metadata filters. Vector proximity is not proof of factual correctness, and a vector database does not replace the authoritative source for structured business records. A RAG system may use both: relational storage for customer records and vector search for relevant support documents.

## Types of vector databases

These terms describe different design choices, not five mutually exclusive product categories. A distributed system can use disk storage, an in-memory cache, a graph index, and time filters together.

### In-memory

Vectors or indexes are held primarily in RAM for fast access. An application computes the query vector and searches the in-memory index. A purely ephemeral database loses its data when the process stops; some systems also persist data separately. **Advantages:** convenient for learning and potentially low-latency access. **Limitations:** capacity and cost depend on available memory, and durability depends on persistence. **Use:** small prototypes or workloads with a working set that fits in RAM. Chroma provides an [ephemeral client](https://docs.trychroma.com/docs/run-chroma/clients).

### Disk-based

Vectors or indexes are stored persistently on disk and accessed as needed, often with caching in memory. **Advantages:** persistence and the ability to handle data larger than available RAM. **Limitations:** disk access and cache behavior can affect latency; backups and disk capacity still matter. **Use:** a local knowledge base that should remain available after an application restart. Chroma's persistent client is a local example; persistence does not mean all search operations avoid RAM.

### Distributed

Multiple machines or nodes work together. Data can be divided into shards and replicated; a query searches relevant shards and combines their results. **Advantages:** can expand capacity and improve availability through appropriately configured replication. **Limitations:** network overhead, operational complexity, and consistency or failure-handling trade-offs. **Use:** large collections or services requiring capacity across machines. [Qdrant's distributed deployment guide](https://qdrant.tech/documentation/operations/distributed_deployment/) describes sharding and replication.

### Graph-based

A graph-based vector **index** connects vectors to nearby vectors, then traverses those links to find approximate nearest neighbors. HNSW uses multiple graph layers to guide search from broad navigation toward nearby candidates. **Advantages:** can make high-dimensional similarity search efficient. **Limitations:** approximate results, index construction and memory costs, and tuning trade-offs. **Use:** semantic search when ANN retrieval is appropriate. Chroma's single-node collections use HNSW. This graph is an index structure; it is different from a knowledge graph representing entities and relationships.

### Time-based

A time-aware vector system stores timestamps with embeddings and supports operations such as filtering by date, time-based partitioning, or retention policies. For example, a query can search only support tickets created in the past month. **Advantages:** can restrict retrieval to relevant periods and simplify data lifecycle management. **Limitations:** timestamps and partitions must be maintained; filtering old data can exclude useful evidence. **Use:** logs, news, event streams, and changing knowledge. This is a data organization or query capability, not a universally defined standalone database category. [Qdrant documents time-based sharding](https://qdrant.tech/documentation/operations/distributed_deployment/).

| Approach | Main idea | Important trade-off |
| --- | --- | --- |
| In-memory | Keep data or index in RAM | Speed and convenience versus RAM capacity and persistence |
| Disk-based | Store data or index on disk | Durability and capacity versus disk access overhead |
| Distributed | Spread work or data across nodes | Capacity and resilience versus operational complexity |
| Graph-based | Navigate an ANN graph such as HNSW | Search efficiency versus approximation and index resources |
| Time-based | Organize or filter vectors by time | Time-relevant retrieval versus possible exclusion of older evidence |

## Hands-on Python walkthrough

The file [chroma_hands_on.py](chroma_hands_on.py) walks through creating a local persistent collection, embedding documents, adding them with metadata, retrieving by ID, similarity search, metadata filtering, and reopening the collection. Read its comments in order, then try changing the example query and adding a document.

From the **repository root**, install the dependencies and run:

```powershell
uv add chromadb sentence-transformers
uv run python "Handbook/05-Chroma-Vector-Database/chroma_hands_on.py"
```

The first run downloads a public embedding model and requires internet access; later runs use the model cache when available. No API key is required. The script creates `chroma_hands_on_db` in the repository root and updates only its example IDs when run again. The generated directory persists after the script finishes; remove it yourself when you no longer need the example data. Scores are model outputs and may vary.

## Understand the code

1. `PersistentClient` stores collection data on disk, so another process can reopen it using the same path. `get_or_create_collection` reuses a matching collection if it already exists.
2. `space="cosine"` selects cosine distance when the collection is created. The default for a new single-node collection is squared L2, so make the metric explicit. Reusing an existing collection does not change its existing metric; use a new collection name if you change model or configuration.
3. `encode_document` produces one vector per text. `upsert` associates vectors with stable IDs, texts, and metadata. Existing matching IDs are updated.
4. `encode_query` makes a compatible question vector. For this particular model, the query/document methods use the same underlying representation unless configured otherwise; the separate methods also work with models that require task-specific prompts.
5. `query_embeddings` is a batch of queries, even for one question. Results are grouped by query, so `[0]` selects the first query's matches. `n_results` requests up to three neighbors.

With cosine distance, **smaller is closer**: $d_{cos}=1-\cos(q,x)$. The order and numeric values are produced by the model and database; no particular result or threshold is guaranteed. The next module explains score interpretation.

## Exercises and references

1. Add a fifth document and unique ID, then query a related question. What fields are stored with the vector?
2. Explain why a persistent collection needs the same embedding model after a restart.
3. What happens if you change the text associated with an existing ID and run `upsert` again?

- [Chroma clients](https://docs.trychroma.com/docs/run-chroma/clients), [collection configuration](https://docs.trychroma.com/docs/collections/configure), and [query API](https://docs.trychroma.com/docs/querying-collections/query-and-get).
- [Course: creating a vector database](https://www.youtube.com/watch?v=mHxLXzYjQRE&t=4668s).
