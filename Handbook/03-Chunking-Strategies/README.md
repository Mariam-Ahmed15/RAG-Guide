# 03 — Chunking Strategies

## Contents

- [Why chunk?](#why-chunk)
- [Units, size, and overlap](#units-size-and-overlap)
- [Boundary strategies](#boundary-strategies)
  - [Fixed-size and sliding windows](#fixed-size-and-sliding-windows)
  - [Sentence-based](#sentence-based)
  - [Recursive character splitting](#recursive-character-splitting)
  - [Structure-aware splitting](#structure-aware-splitting)
  - [Semantic splitting](#semantic-splitting)
  - [Hierarchical and parent-child](#hierarchical-and-parent-child)
  - [Agentic chunking](#agentic-chunking)
- [Contextual representation and indexing](#contextual-representation-and-indexing)
  - [Late chunking](#late-chunking)
  - [Contextual retrieval](#contextual-retrieval)
- [Comparison and selection](#comparison-and-selection)
- [Key takeaways and exercises](#key-takeaways-and-exercises)
- [References](#references)

## Why chunk?

Chunking divides a document into smaller units for indexing and retrieval. A retriever searching a whole book may return too much irrelevant text; one searching individual words may lose the relationships needed to answer a question. A useful chunk balances a focused retrieval signal with enough context to interpret the evidence. Choice of boundaries also influences embedding input limits, index size, citation precision, and how much context reaches the generator.

```mermaid
flowchart LR
    A[Document] --> B[Choose boundaries]
    B --> C[Chunks and metadata]
    C --> D[Represent and index]
    Q[Question] --> R[Retrieve]
    D --> R
    R --> G[Answer using evidence]
```

These are theoretical trade-offs, not measured results for this repository. No single size or strategy is best for all documents, questions, and models.

## Units, size, and overlap

**Characters** are text code points as counted by Python's `len`; visual characters can consist of multiple code points. **Words** are language-dependent units; whitespace splitting is a rough approximation. **Tokens** are model-specific units produced by a tokenizer, and do not have a fixed conversion to characters or words. Enforce a model limit with the appropriate tokenizer rather than an assumed conversion.

**Chunk size** is the target or maximum length in a chosen unit. Small chunks can isolate a precise fact but omit its antecedent; large chunks retain more context but may combine unrelated topics and use more of the context budget. **Overlap** repeats text at adjacent boundaries. It can keep a boundary-spanning statement together, but increases indexing work and can cause redundant hits. Some splitters specify target overlap rather than guaranteeing an exact amount.

For a fixed window of size $S$ and overlap $O$, the stride is $S-O$ when $0 \le O < S$. A window of 100 tokens with 20-token overlap advances 80 tokens. In long text, the approximate duplication factor is $S/(S-O)$; actual costs also depend on edge effects and tokenization.

## Boundary strategies

### Fixed-size and sliding windows

**Mechanism:** Choose a unit and cut at fixed lengths. A sliding window applies a stride; stride smaller than size produces overlap, and stride equal to size produces non-overlapping fixed chunks. These are closely related, not independent choices.

1. Select a size and overlap in the same unit.
2. Emit the first window, then move by the stride.
3. Stop at the end; retain source offsets for traceability.

```python
def windows(text: str, size: int, overlap: int) -> list[str]:
    """Illustrate character windows, not model-token limits."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Require size > 0 and 0 <= overlap < size")
    result = []
    for start in range(0, len(text), size - overlap):
        result.append(text[start:start + size])
        if start + size >= len(text):
            break
    return result

print(windows("abcdefghij", size=4, overlap=1))
# ['abcd', 'defg', 'ghij']
```

**Advantages:** Simple and predictable; useful as a baseline and for hard length limits. **Limitations:** Can cut words, sentences, or tables; overlap duplicates text. **Use:** Uniform text or a simple baseline. For token windows, use the actual embedding tokenizer and handle decoding carefully.

### Sentence-based

**Mechanism:** Identify sentences, then pack consecutive sentences up to a target length. If one sentence exceeds the maximum, split it with a fallback. Example: group “The policy starts in May.” with “It applies to contractors.” rather than cutting the pronoun away from its antecedent.

**Advantages:** Readable and often preserves complete statements. **Limitations:** Sentence detection can fail on abbreviations, multilingual punctuation, or noisy extraction; sentence boundaries do not necessarily match topic boundaries. **Use:** Prose reports or articles where statements are meaningful units. Use a language-aware sentence segmenter; splitting on a period alone is not reliable.

### Recursive character splitting

**Mechanism:** Try separators in priority order, usually paragraph break, newline, space, and finally a character fallback. Recursively split oversized pieces, then merge smaller pieces toward a size target. It respects formatting where possible but is not a semantic model.

```sh
uv add langchain-text-splitters
```

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

text = "Refunds\n\nReturns are accepted within 30 days.\nKeep your receipt."
splitter = RecursiveCharacterTextSplitter(
    chunk_size=35,          # Maximum measured by length_function.
    chunk_overlap=5,        # Target overlap, not a guaranteed exact count.
    length_function=len,    # Python characters, not tokens.
    is_separator_regex=False,
)
for chunk in splitter.split_text(text):
    print(repr(chunk))
```

**Advantages:** Configurable, fast, and a useful general-purpose baseline. **Limitations:** Text layout may not reflect meaning; default separators may split words in languages without spaces. **Use:** Mixed prose with reasonably reliable formatting; customize separators for the language and domain. See [LangChain's recursive splitter guide](https://docs.langchain.com/oss/python/integrations/splitters/recursive_text_splitter).

### Structure-aware splitting

**Mechanism:** Parse headings, paragraphs, lists, tables, or code constructs; group content using those elements, carrying hierarchy as metadata. Split oversized elements with a fallback. For example, a manual's “Safety” heading and its warning paragraph should remain associated.

**Advantages:** Preserves author-defined context and navigable citations. **Limitations:** Requires reliable parsing; tables or long sections may still exceed limits. **Use:** HTML/Markdown manuals, code, contracts, or documents where layout encodes meaning. Preserve table headers with rows and verify PDF reading order.

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter

text = "# Returns\n\n## Eligibility\nReturn items within 30 days."
splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "section"), ("##", "subsection")])
for doc in splitter.split_text(text):
    print(doc.page_content, doc.metadata)
```

The tuples map Markdown header syntax to metadata keys; further split oversized sections if needed. By default headings may be stored as metadata rather than embedded content, so explicitly include relevant headings when constructing retrievable text.

### Semantic splitting

**Mechanism:** Segment into sentences or other units, embed each unit or local window, and compare adjacent representations. Place a boundary where similarity drops beyond a threshold; then enforce size limits and handle oversized spans. Specific algorithms vary.

**Advantages:** Can follow topic transitions even with weak formatting. **Limitations:** Extra embedding cost and threshold tuning; results depend on the model, language, and window, and coherent chunks are not necessarily relevant to a future query. **Use:** Long documents with topic shifts when simpler boundary methods demonstrably omit useful context. For example, group sentences about warranty separately from a later section about shipping even when no heading is present.

### Hierarchical and parent-child

**Mechanism:** Split a document into larger parents and smaller children. Index children, retrieve relevant child matches, look up their parent IDs, deduplicate parents, and provide selected parent text to the generator within its context budget.

```mermaid
flowchart LR
    P[Parent section] --> C1[Child 1]
    P --> C2[Child 2]
    Q[Question] --> R[Retrieve child]
    C1 --> R
    C2 --> R
    R --> L[Look up parent]
    L --> G[Generator gets parent context]
```

**Advantages:** Small matching units can lead to larger, interpretable context. **Limitations:** Requires linked storage and deduplication; parents may include irrelevant text or exceed the prompt budget. **Use:** Detailed manuals where a sentence is easy to match but surrounding instructions are needed. Parent-child describes both a hierarchy of boundaries and a retrieval/expansion pattern; these can be configured separately.

### Agentic chunking

**Mechanism:** An LLM-based process reads text and proposes meaningful chunks, labels, or assignments, potentially revising them as it sees additional content. Implementations differ: “agentic” does not specify a standard algorithm. Validate the resulting boundaries, preserve source spans, enforce limits, and handle model failures.

**Advantages:** Can use richer context and domain instructions for irregular documents. **Limitations:** Model calls increase cost and latency; outputs can be inconsistent, omit text, or invent labels. Sensitive content may leave the local environment. **Use:** Complex, high-value documents when simpler parsing cannot preserve required relationships and the extra operational cost is justified. A model-generated summary is not a verbatim source citation.

## Contextual representation and indexing

The following methods address lost surrounding context, but they are not simply alternative rules for deciding where to cut text. Both can be combined with other boundary strategies.

### Late chunking

**Motivation:** A passage such as “Its population increased” may be unclear when embedded alone, even if the prior paragraph names the city.

**Mechanism:** Tokenize and encode a long document with a compatible long-context embedding model. Obtain contextual token representations *before pooling*, map chosen chunk spans to token positions, and pool the token vectors within each span into a chunk vector. Thus, token representations can incorporate surrounding document context before pooling. Index the resulting chunk vectors with their original text and source spans. The [late chunking paper](https://arxiv.org/abs/2409.04701) describes this process; documents exceeding the model limit require a long-document strategy.

```mermaid
flowchart LR
    D[Long document] --> E[Contextual token encoder]
    E --> T[Token representations]
    B[Chunk token spans] --> P[Pool vectors per span]
    T --> P
    P --> I[Chunk vectors and source text]
```

**Advantages:** Chunk vectors can reflect context outside the chunk without generating contextual descriptions. **Limitations:** Needs token-level model outputs, correct span alignment, suitable pooling and a model with enough context; many hosted embedding APIs expose only pooled vectors. Long inputs can be expensive and unrelated surrounding material may influence representations. **Use:** Context-dependent passages when a compatible embedding model and infrastructure are available. It is an embedding pipeline technique, not a rule for choosing the spans.

### Contextual retrieval

**Motivation:** A chunk may omit a document title, entity, or period needed to match a question.

**Mechanism:** Choose chunks first. For each chunk, generate or derive a short description of its document-level context; prepend it to the chunk when building the embedding and optionally the lexical index (such as BM25). Retrieve the contextualized representations, while retaining the original passage and provenance for verification. [Anthropic's approach](https://www.anthropic.com/research/contextual-retrieval) uses contextual embeddings and contextual BM25.

For example, augment “Its population increased” with “This passage describes Berlin's population in the 2020 report.” The prefix is generated context, not necessarily source evidence.

**Advantages:** Can make implicit entities or scope explicit for dense and lexical search. **Limitations:** Context generation adds cost and latency, may be incorrect, and can expose data to a provider. Generated prefixes need validation and should remain distinguishable from source material. **Use:** Collections with many ambiguous, context-dependent passages where additional indexing work is justified. It changes indexing representations, not necessarily boundaries.

## Comparison and selection

| Method | Layer | Strength | Main trade-off |
| --- | --- | --- | --- |
| Fixed / sliding windows | Boundary | Predictable size | Splits meaning; overlap duplicates |
| Sentence | Boundary | Complete statements | Segmentation errors; variable size |
| Recursive | Boundary | Practical formatting-aware baseline | Not truly semantic |
| Structure-aware | Boundary | Preserves document hierarchy | Depends on parsing quality |
| Semantic | Boundary | Adapts to topic changes | Additional model cost and tuning |
| Parent-child | Boundaries and retrieval | Focused matching with broader context | Extra storage and context expansion |
| Agentic | Boundary or organization | Flexible domain-aware decisions | Cost, nondeterminism, and validation |
| Late chunking | Embedding representation | Contextual token vectors | Long-context model and token access |
| Contextual retrieval | Index representation | Explicit contextual descriptions | Generated context can be wrong |

### Choosing size

1. Identify the embedding model's actual token limit and reserve room for any added context or special tokens.
2. Consider the question: a precise fact may need less text than a procedure or multi-paragraph explanation.
3. Choose an interpretable initial size and overlap, based on document structure and the generator's total prompt budget; account for multiple retrieved chunks.
4. Inspect example boundaries and provenance. When empirical evaluation is later appropriate, compare alternatives using representative questions and known supporting passages; no universal number is guaranteed.

### Choosing a strategy

Start with recursive splitting for ordinary prose, structure-aware parsing for reliable headings and tables, or content-specific boundaries for code and conversation. Consider semantic or agentic approaches when simpler boundaries fail on the actual material. Use parent-child retrieval when precise matching needs broader context, and consider late chunking or contextual retrieval when representation loses document context. Mix methods where appropriate, and account for latency, privacy, and maintainability.

## Key takeaways and exercises

- Chunk boundaries, embeddings, indexing, and retrieval expansion are separate design choices.
- Size and overlap trade context retention against noise, cost, and duplicate results.
- **Exercises:** Explain how overlap can preserve a sentence split by a fixed boundary. Compare a child hit with its returned parent. Why can a generated contextual prefix be unsafe to cite as source evidence? Describe what token-level output late chunking needs.

## References

- [LangChain recursive splitter](https://docs.langchain.com/oss/python/integrations/splitters/recursive_text_splitter).
- [LangChain Markdown header splitter](https://docs.langchain.com/oss/python/integrations/splitters/markdown_header_metadata_splitter).
- [Unstructured chunking](https://docs.unstructured.io/open-source/core-functionality/chunking).
- [Günther et al., Late Chunking](https://arxiv.org/abs/2409.04701).
- [Anthropic, Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval).
- [Primary learning resource](https://www.youtube.com/watch?v=mHxLXzYjQRE).
