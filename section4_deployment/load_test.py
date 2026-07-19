import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import httpx


SECTION_DIR = Path(__file__).resolve().parent
JSON_RESULTS = SECTION_DIR / "load_test_results.json"
MARKDOWN_RESULTS = SECTION_DIR / "LOAD_TEST_RESULTS.md"

REQUEST_COUNT = 10

PROMPTS = [
    "Explain RAG in two short sentences.",
    "Give three benefits of model quantization.",
    "What is an API gateway?",
    "Explain Docker containers briefly.",
    "Give two methods for reducing API latency.",
    "What is horizontal autoscaling?",
    "Explain request batching.",
    "What is time to first token?",
    "Give two production monitoring metrics.",
    "Explain why queueing protects an AI service.",
]


def percentile(values: list[float], value: float) -> float:
    ordered = sorted(values)

    if not ordered:
        return 0.0

    index = (len(ordered) - 1) * value
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower

    result = (
        ordered[lower] * (1 - fraction)
        + ordered[upper] * fraction
    )

    return round(result, 4)


async def send_request(
    client: httpx.AsyncClient,
    base_url: str,
    request_id: int,
    prompt: str,
) -> dict:
    started_at = time.perf_counter()
    first_token_at = None
    received_text = ""

    try:
        async with client.stream(
            "POST",
            f"{base_url}/generate-stream",
            json={
                "prompt": prompt,
                "max_new_tokens": 32,
                "temperature": 0,
            },
        ) as response:
            response.raise_for_status()

            async for chunk in response.aiter_text():
                if chunk:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()

                    received_text += chunk

        finished_at = time.perf_counter()

        return {
            "request_id": request_id,
            "success": True,
            "status_code": response.status_code,
            "ttft_seconds": round(
                (first_token_at - started_at)
                if first_token_at
                else finished_at - started_at,
                4,
            ),
            "total_latency_seconds": round(
                finished_at - started_at,
                4,
            ),
            "response_preview": received_text[:100],
        }

    except Exception as exc:
        return {
            "request_id": request_id,
            "success": False,
            "error": str(exc),
            "ttft_seconds": None,
            "total_latency_seconds": round(
                time.perf_counter() - started_at,
                4,
            ),
        }


async def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000",
    )

    args = parser.parse_args()

    timeout = httpx.Timeout(
        connect=20,
        read=300,
        write=20,
        pool=300,
    )

    wall_started_at = time.perf_counter()

    async with httpx.AsyncClient(
        timeout=timeout,
    ) as client:
        tasks = [
            send_request(
                client,
                args.url,
                index,
                prompt,
            )
            for index, prompt in enumerate(
                PROMPTS,
                start=1,
            )
        ]

        results = await asyncio.gather(*tasks)

    wall_seconds = time.perf_counter() - wall_started_at

    successful = [
        item
        for item in results
        if item["success"]
    ]

    ttft_values = [
        item["ttft_seconds"]
        for item in successful
    ]

    latency_values = [
        item["total_latency_seconds"]
        for item in successful
    ]

    summary = {
        "target_url": args.url,
        "concurrent_requests": REQUEST_COUNT,
        "successful_requests": len(successful),
        "failed_requests": REQUEST_COUNT - len(successful),
        "wall_time_seconds": round(wall_seconds, 4),
        "ttft": {
            "average_seconds": round(
                statistics.mean(ttft_values),
                4,
            ) if ttft_values else None,
            "p50_seconds": percentile(
                ttft_values,
                0.50,
            ),
            "p95_seconds": percentile(
                ttft_values,
                0.95,
            ),
        },
        "total_latency": {
            "average_seconds": round(
                statistics.mean(latency_values),
                4,
            ) if latency_values else None,
            "p50_seconds": percentile(
                latency_values,
                0.50,
            ),
            "p95_seconds": percentile(
                latency_values,
                0.95,
            ),
        },
        "requests": results,
    }

    JSON_RESULTS.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    markdown = f"""# Section 4 — Load Test Results

## Test configuration

- Endpoint: `{args.url}/generate-stream`
- Concurrent requests: {REQUEST_COUNT}
- Maximum generated tokens per request: 32

## Summary

| Metric | Result |
|---|---:|
| Successful requests | {summary['successful_requests']} |
| Failed requests | {summary['failed_requests']} |
| Wall time | {summary['wall_time_seconds']} sec |
| Average TTFT | {summary['ttft']['average_seconds']} sec |
| P50 TTFT | {summary['ttft']['p50_seconds']} sec |
| P95 TTFT | {summary['ttft']['p95_seconds']} sec |
| Average total latency | {summary['total_latency']['average_seconds']} sec |
| P50 total latency | {summary['total_latency']['p50_seconds']} sec |
| P95 total latency | {summary['total_latency']['p95_seconds']} sec |

The API accepts requests concurrently but limits simultaneous GPU generation
to protect the single GPU and avoid unsafe concurrent access to the same model.
Queued requests therefore have higher time-to-first-token values.
"""

    MARKDOWN_RESULTS.write_text(
        markdown,
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))
    print(f"\nSaved: {JSON_RESULTS}")
    print(f"Saved: {MARKDOWN_RESULTS}")


if __name__ == "__main__":
    asyncio.run(main())
