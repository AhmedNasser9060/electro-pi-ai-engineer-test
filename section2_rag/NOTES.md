# Section 2 — Technical Notes

## Document choice

I used three small Markdown documents describing the fictional QuickBite food
delivery service. They cover orders, payments and refunds, and customer
support. Markdown was selected because it keeps the demonstration small,
readable, and easy to reproduce without requiring PDF parsing dependencies.

## Pipeline design

The pipeline loads the Markdown files as LangChain documents and records the
source filename in each document's metadata.

`RecursiveCharacterTextSplitter` divides the documents into chunks of up to
450 characters with an overlap of 80 characters. The overlap reduces the risk
of losing information when an idea crosses a chunk boundary.

The chunks are embedded using Gemini embeddings and stored in a local FAISS
vector index. At query time, the system retrieves the three nearest chunks and
filters them using a minimum relevance score of 0.55.

Only chunks passing that threshold are sent to Gemini. The prompt explicitly
restricts the model to the supplied context and requires citations in the form
`[filename#chunk-number]`.

When no retrieved chunk passes the threshold, the application returns a fixed
no-context response without calling the answer-generation model. This provides
an explicit hallucination guard and avoids unnecessary generation cost.

## Improvements for longer documents

For longer documents, I would avoid relying on a single fixed character-based
chunk size. I would first split by document structure, such as headings,
sections, paragraphs, tables, and page boundaries, and then split oversized
sections into smaller overlapping chunks.

I would preserve richer metadata including document title, section heading,
page number, and paragraph position. This would improve both filtering and the
quality of user-facing citations.

If dense vector retrieval produced weak results, I would introduce hybrid
search that combines semantic embeddings with keyword or BM25 retrieval.
Keyword retrieval is especially useful for exact identifiers, product names,
dates, and uncommon technical terms.

I would retrieve a larger candidate set and use a cross-encoder or LLM-based
reranker to select the most relevant chunks before generation. Parent-document
retrieval could also return a wider surrounding section after locating a
relevant small child chunk.

The relevance threshold should be evaluated using a labelled question set
rather than selected from only a few examples. I would measure retrieval recall,
answer correctness, citation correctness, and the false-answer rate for
unsupported questions.

## Current limitations

- The knowledge base contains only three short Markdown documents.
- The relevance threshold was validated on a small demonstration set.
- The FAISS index is local and intended for a single-process demo.
- The application does not yet include hybrid retrieval or reranking.
- Index deserialization is enabled only because the index was created locally
  by this project and is not accepted from an untrusted source.
