# Section 4 — Technical Notes

## Deployment choice

I used FastAPI because it provides a simple typed REST interface, automatic
OpenAPI documentation, request validation, and native support for streaming
responses.

The model is Qwen2.5-1.5B-Instruct loaded in 4-bit NF4 using bitsandbytes. This
configuration was selected because the Section 3 benchmark showed a large
reduction in GPU memory usage compared with FP16.

The service provides:

- `/health` for readiness and model status.
- `/generate` for a complete JSON response.
- `/generate-stream` for incremental text delivery.

The application is containerized with a CUDA-enabled PyTorch base image and is
started with one Uvicorn worker. One process owns the model and GPU memory.

## Concurrent-request behavior

The load test sends ten requests concurrently to the streaming endpoint and
records time to first token and total request latency.

The API accepts connections concurrently, while a bounded generation semaphore
limits simultaneous access to the single model. Requests may therefore wait in
a queue instead of causing uncontrolled GPU-memory usage.

## Serving 50 concurrent users

For 50 concurrent users, I would use an optimized inference server that supports
continuous batching, such as vLLM or TGI, instead of generating each request
independently.

I would add a request queue with maximum length, timeouts, cancellation, and
back-pressure. When the queue is full, the service should return a clear busy
response instead of exhausting memory.

Horizontal autoscaling would add GPU replicas based on queue depth, active
requests, GPU utilization, latency, and time-to-first-token. A load balancer
would distribute requests across healthy replicas.

Caching could avoid repeated generation for deterministic and frequently asked
prompts. Cache keys must include the model version and generation settings.

Production monitoring should include request rate, error rate, queue depth,
GPU memory, GPU utilization, TTFT, total latency, generated tokens, and tokens
per second.

## Limitations

- The demo uses one RTX 4060 GPU.
- Generation concurrency is intentionally limited to one.
- The service does not implement authentication or rate limiting.
- The model cache is mounted from the host during the Docker demonstration.
- The load test is small and intended to demonstrate latency awareness rather
  than represent full production capacity.
