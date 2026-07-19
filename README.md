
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

## Section 3 — Quantization

This section compares the same open-weight model in FP16 and 4-bit NF4.

### Hardware used

- NVIDIA GeForce RTX 4060
- 8 GB VRAM

### Install

~~~powershell
python -m pip install -r section3_quantization\requirements.txt
~~~

### Run both benchmarks

~~~powershell
python section3_quantization\benchmark.py --mode both
~~~

The first run downloads `Qwen/Qwen2.5-1.5B-Instruct` from Hugging Face.

### Run one mode only

~~~powershell
python section3_quantization\benchmark.py --mode fp16
python section3_quantization\benchmark.py --mode 4bit
~~~

### Results

- Raw measurements: `section3_quantization/benchmark_results.json`
- Human-readable comparison: `section3_quantization/RESULTS.md`
- Trade-off discussion: `section3_quantization/NOTES.md`

## Section 4 — Model Deployment

A FastAPI inference service serving the quantized model from Section 3.

### Features

- REST generation endpoint
- Streaming generation endpoint
- Request validation
- GPU inference using 4-bit NF4
- Docker container with NVIDIA GPU support
- Ten-request concurrent load test
- TTFT and total-latency measurements

### Run locally

~~~powershell
python -m uvicorn section4_deployment.app:app --host 127.0.0.1 --port 8000
~~~

### API endpoints

- `GET /health`
- `POST /generate`
- `POST /generate-stream`
- `GET /docs`

### Build Docker image

~~~powershell
docker build -f section4_deployment/Dockerfile -t electro-pi-llm-api:1.0 .
~~~

### Run with NVIDIA GPU

~~~powershell
docker run --gpus all -p 8000:8000 electro-pi-llm-api:1.0
~~~

### Load test

~~~powershell
python section4_deployment/load_test.py
~~~

### Results and notes

- `section4_deployment/LOAD_TEST_RESULTS.md`
- `section4_deployment/load_test_results.json`
- `section4_deployment/NOTES.md`
