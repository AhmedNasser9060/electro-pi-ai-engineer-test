# Section 4 — Load Test Results

## Test configuration

- Endpoint: `http://127.0.0.1:8000/generate-stream`
- Concurrent requests: 10
- Maximum generated tokens per request: 32

## Summary

| Metric | Result |
|---|---:|
| Successful requests | 10 |
| Failed requests | 0 |
| Wall time | 22.7885 sec |
| Average TTFT | 10.4081 sec |
| P50 TTFT | 10.3983 sec |
| P95 TTFT | 19.4454 sec |
| Average total latency | 12.4405 sec |
| P50 total latency | 12.5085 sec |
| P95 total latency | 21.4287 sec |

The API accepts requests concurrently but limits simultaneous GPU generation
to protect the single GPU and avoid unsafe concurrent access to the same model.
Queued requests therefore have higher time-to-first-token values.
