
## Section 2 — LangChain RAG

A small retrieval-augmented generation pipeline over three QuickBite Markdown
documents covering orders, payments, refunds, and customer support.

### Features

- Markdown document loading
- Recursive text chunking
- Gemini embeddings
- Local FAISS vector store
- Relevance-score filtering
- Answers with source-chunk citations
- Explicit no-relevant-context handling

### Install

~~~powershell
python -m pip install -r section2_rag\requirements.txt
~~~

### Build the vector index

~~~powershell
python section2_rag\build_index.py
~~~

This creates the local index under:

~~~text
section2_rag/vector_store/
~~~

The generated vector store is excluded from Git and can be rebuilt from the
included source documents.

### Ask a question

~~~powershell
python section2_rag\rag.py "How long does a card refund normally take?"
~~~

Additional examples:

~~~powershell
python section2_rag\rag.py "When can I cancel an order without a fee?"
python section2_rag\rag.py "What is the salary of the QuickBite CEO?"
~~~

For unsupported questions, the application returns:

~~~text
I could not find relevant information in the provided documents.
~~~

### Documentation

- Actual outputs: `section2_rag/example_outputs.md`
- Retrieval and chunking notes: `section2_rag/NOTES.md`
- Source documents: `section2_rag/documents/`
