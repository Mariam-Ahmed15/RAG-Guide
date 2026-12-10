# 02 — Document Loading and Processing

## Contents

- [Ingestion and data types](#ingestion-and-data-types)
- [Document objects and metadata](#document-objects-and-metadata)
- [Loader comparison](#loader-comparison)
- [Loader examples](#loader-examples)
- [Parsing, OCR, and complex layouts](#parsing-ocr-and-complex-layouts)
- [Cleaning and preprocessing](#cleaning-and-preprocessing)
- [Key takeaways and exercises](#key-takeaways-and-exercises)
- [References](#references)

## Ingestion and data types

Document ingestion converts source information into a consistent representation suitable for indexing. It solves the mismatch between varied source formats and the text, metadata, and identifiers needed by downstream retrieval. A loader reads a source; parsing interprets its format and extracts content; preprocessing prepares the result. These stages may be combined by a particular loader.

```mermaid
flowchart LR
    A[Files, web pages, databases] --> B[Load source]
    B --> C[Parse structure or OCR]
    C --> D[Clean and validate]
    D --> E[Documents and provenance]
    E --> F[Chunk and index]
```

| Data type | Characteristics | Examples | Ingestion concern |
| --- | --- | --- | --- |
| Structured | Consistent schema and fields | Relational records, uniform CSV | Preserve field meaning, types, and identifiers |
| Semi-structured | Flexible but recognizable structure | JSON, HTML, XML | Select relevant fields and retain hierarchy |
| Unstructured | No uniform machine-readable schema | Free text, PDFs, scans | Extract text, reading order, and provenance |

These categories describe organization rather than file extensions: a PDF may contain tables and machine-readable text, while JSON can hold unstructured prose.

## Document objects and metadata

A LangChain `Document` contains `page_content` (text) and `metadata` (a dictionary of descriptive fields). Metadata can include source path, page number, title, or custom identifiers. It enables filtering, citations, deduplication, and traceability; metadata alone is not necessarily included in the text embedded for search. A page number's indexing convention depends on the loader. Avoid placing secrets or sensitive identifiers in metadata that unauthorized users can retrieve.

```sh
uv add langchain-core
```

```python
from langchain_core.documents import Document

doc = Document(
    page_content="The return period is 30 days.",
    metadata={"source": "returns.txt", "section": "Returns"},
)
print(doc.page_content)
print(doc.metadata["source"])
```

## Loader comparison

| Loader | Input and usual unit | Use when | Limitations |
| --- | --- | --- | --- |
| `TextLoader` | Plain text file; a document | Text is already extracted | Encoding must match; no layout interpretation |
| `PyPDFLoader` | PDF; pages or a single document depending on mode | PDF has extractable text | Reading order, tables, and scanned pages can be problematic |
| `CSVLoader` | CSV; typically one document per row | Records have useful text fields | Rows may lose schema relationships; choose metadata fields |
| `JSONLoader` | JSON; selected values or records | A jq expression identifies desired content | Requires correct schema and jq dependency |
| `DirectoryLoader` | Files matched by a glob, delegated to a loader | Batch ingestion of similar files | Mixed formats require suitable loader configuration; handle failures |
| `WebBaseLoader` | HTML pages | Retrieving publicly accessible static pages | Dynamic JavaScript, access rules, and HTML noise may require different tools |

**Maintenance status:** The six requested loader classes below are from `langchain-community`, which LangChain has [sunset](https://github.com/langchain-ai/langchain-community/issues/674). These examples explain legacy APIs that may still appear in tutorials; they are not maintained integrations. LangChain recommends maintained partner packages for new work, especially for PDF and common file formats. Consult the official [document loader integrations](https://docs.langchain.com/oss/python/integrations/document_loaders) to select a supported replacement and check its API. The user's requested class names cannot all be demonstrated as currently maintained integrations.

## Loader examples

Each block is independent. The local examples create their own temporary inputs, do not require credentials, and discard those inputs when finished. Install the packages used below in a uv project:

```sh
uv add langchain-community langchain-core pypdf jq beautifulsoup4
```

### TextLoader

`encoding` controls decoding; a mismatch can fail or corrupt text. This loader is suitable when the source already contains clean plain text.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from langchain_community.document_loaders import TextLoader

with TemporaryDirectory() as directory:
    path = Path(directory) / "policy.txt"
    path.write_text("Returns are accepted within 30 days.", encoding="utf-8")
    docs = TextLoader(str(path), encoding="utf-8").load()
    print(docs[0].page_content)
    print(docs[0].metadata)
```

### PyPDFLoader

`mode="page"` returns page-oriented documents and page metadata. This example needs an existing text-based `sample.pdf` in the current directory; provide one before running. PDF page metadata is typically zero-based; inspect it before displaying human-facing citations.

```python
from langchain_community.document_loaders import PyPDFLoader

pages = PyPDFLoader("sample.pdf", mode="page").load()
for page in pages:
    print(page.metadata.get("page"), page.page_content[:120])
```

The loader extracts embedded text through `pypdf`; it is not a general OCR system. Page boundaries can separate a paragraph or table.

### CSVLoader

`metadata_columns` preserves selected columns in metadata. The other fields are rendered as row text by default; inspect the generated representation before indexing.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from langchain_community.document_loaders.csv_loader import CSVLoader

with TemporaryDirectory() as directory:
    path = Path(directory) / "products.csv"
    path.write_text("id,name,description\n1,Notebook,Reusable paper notebook\n", encoding="utf-8")
    rows = CSVLoader(file_path=str(path), metadata_columns=("id",), encoding="utf-8").load()
    print(rows[0].page_content)
    print(rows[0].metadata)
```

### JSONLoader

`jq_schema` selects records; `content_key` selects the text field from each record. Here `.items[]` iterates the array. `jq` is a Python dependency for this loader; the input schema must match the expression.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from langchain_community.document_loaders import JSONLoader

with TemporaryDirectory() as directory:
    path = Path(directory) / "articles.json"
    path.write_text(json.dumps({"items": [{"text": "RAG retrieves evidence."}]}), encoding="utf-8")
    docs = JSONLoader(file_path=str(path), jq_schema=".items[]", content_key="text").load()
    print(docs[0].page_content)
```

### DirectoryLoader

`glob` selects files and `loader_cls` chooses the loader for each. Use a separate configuration for different file types. Large directories may require lazy loading, error reporting, and resource controls.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from langchain_community.document_loaders import DirectoryLoader, TextLoader

with TemporaryDirectory() as directory:
    Path(directory, "a.txt").write_text("One document.", encoding="utf-8")
    loader = DirectoryLoader(directory, glob="*.txt", loader_cls=TextLoader,
                             loader_kwargs={"encoding": "utf-8"})
    for doc in loader.load():
        print(doc.page_content, doc.metadata)
```

### WebBaseLoader

This example requires network access and sends a request to the listed public site. Respect site terms and robots policies, and load only URLs you are authorized to access. HTML extraction is not browser rendering; dynamic pages may require another approach.

```python
from langchain_community.document_loaders import WebBaseLoader

docs = WebBaseLoader("https://example.com/").load()
print(docs[0].page_content[:300])
print(docs[0].metadata)
```

## Parsing, OCR, and complex layouts

Parsing converts source-format structures into text and elements. PDF extraction may read a hidden text layer in an order different from the visible page. Scanned documents contain images, so optical character recognition (OCR) estimates text from pixels; language settings, image quality, rotation, and handwriting affect accuracy. A layout-aware parser can identify regions, headings, columns, tables, or images before assembling text. For tables, preserve row-column relationships, headers, units, captions, and page locations where possible. Verify extracted samples against originals: a fluent downstream answer cannot repair missing or reordered evidence.

## Cleaning and preprocessing

1. Normalize encoding and line endings; remove actual extraction artifacts, not meaningful text.
2. Identify repeated headers and footers carefully, retaining useful document context.
3. Preserve headings, lists, tables, and source locations; avoid flattening relationships indiscriminately.
4. Validate empty pages, text length, OCR quality, and suspicious character sequences.
5. Track source versions and transformations so updates and citations remain traceable.

Cleaning rules are domain-specific. Aggressive whitespace, punctuation, or duplicate removal can destroy code, tables, legal clauses, or identifiers.

## Key takeaways and exercises

- A loader exposes content and provenance; the quality of extraction limits all later steps.
- Choose the loader based on actual format and layout, not file extension alone.
- **Exercises:** Identify the loader for a folder of text files. Explain why a scanned PDF can return empty text. Describe which metadata would let a user verify a table-based answer.

## References

- [LangChain document loader integrations](https://docs.langchain.com/oss/python/integrations/document_loaders).
- [LangChain Document API](https://reference.langchain.com/python/langchain-core/documents/base/Document).
- [pypdf text extraction and OCR limitations](https://pypdf.readthedocs.io/en/stable/user/extract-text.html).
- [Unstructured partitioning concepts](https://docs.unstructured.io/open-source/core-functionality/partitioning).
- [Primary learning resource](https://www.youtube.com/watch?v=mHxLXzYjQRE).
