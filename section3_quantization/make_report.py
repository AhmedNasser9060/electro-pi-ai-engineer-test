import html
import json
import re
from pathlib import Path


SECTION_DIR = Path(__file__).resolve().parent
RESULTS_JSON = SECTION_DIR / "benchmark_results.json"
REPORT_PATH = SECTION_DIR / "RESULTS.md"


def format_compliance(prompt_id: int, text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    bullet_lines = [
        line for line in lines
        if re.match(r"^([-*]|\d+[.)])\s+", line)
    ]

    if prompt_id == 1:
        sentences = [
            item for item in re.split(r"[.!?]+", text)
            if item.strip()
        ]
        return "Pass" if len(sentences) == 3 else "Review"

    if prompt_id == 2:
        has_function = "def " in text and "->" in text
        has_example = "print(" in text or "Example" in text
        return "Pass" if has_function and has_example else "Review"

    if prompt_id == 3:
        return "Pass" if "150" in text else "Review"

    if prompt_id == 4:
        return "Pass" if len(bullet_lines) == 2 else "Review"

    if prompt_id == 5:
        return "Pass" if len(bullet_lines) >= 3 else "Review"

    return "Review"


def main() -> None:
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))

    fp16 = data["modes"]["fp16"]
    quantized = data["modes"]["4bit"]

    memory_reduction = (
        (
            fp16["maximum_peak_gpu_memory_gib"]
            - quantized["maximum_peak_gpu_memory_gib"]
        )
        / fp16["maximum_peak_gpu_memory_gib"]
        * 100
    )

    speed_change = (
        (
            quantized["average_tokens_per_second"]
            - fp16["average_tokens_per_second"]
        )
        / fp16["average_tokens_per_second"]
        * 100
    )

    environment = data["environment"]

    lines = [
        "# Section 3 — Quantization Benchmark Results",
        "",
        "## Environment",
        "",
        f"- Model: `{data['model']}`",
        f"- GPU: `{environment['gpu']}`",
        f"- GPU memory: `{environment['gpu_total_memory_gib']} GiB`",
        f"- Python: `{environment['python']}`",
        f"- PyTorch: `{environment['pytorch']}`",
        f"- CUDA used by PyTorch: `{environment['pytorch_cuda']}`",
        "",
        "## Summary",
        "",
        "| Mode | Peak GPU memory | Average throughput | Load time | Peak process RAM |",
        "|---|---:|---:|---:|---:|",
        (
            f"| FP16 | {fp16['maximum_peak_gpu_memory_gib']} GiB | "
            f"{fp16['average_tokens_per_second']} tokens/sec | "
            f"{fp16['load_seconds']} sec | "
            f"{fp16['peak_process_ram_gib']} GiB |"
        ),
        (
            f"| 4-bit NF4 | {quantized['maximum_peak_gpu_memory_gib']} GiB | "
            f"{quantized['average_tokens_per_second']} tokens/sec | "
            f"{quantized['load_seconds']} sec | "
            f"{quantized['peak_process_ram_gib']} GiB |"
        ),
        "",
        "## Observed trade-off",
        "",
        (
            f"The 4-bit NF4 model reduced peak GPU memory by "
            f"**{memory_reduction:.1f}%** compared with FP16."
        ),
        (
            f"On this RTX 4060 and software configuration, its average "
            f"throughput changed by **{speed_change:.1f}%**."
        ),
        "",
        (
            "This benchmark shows that lower precision does not automatically "
            "guarantee higher speed. The quantized model used much less GPU "
            "memory, while bitsandbytes dequantization overhead made generation "
            "slower in this specific environment."
        ),
        "",
        "## Qualitative comparison",
        "",
        (
            "Both modes used the same five prompts, deterministic generation, "
            "and the same maximum-token limit. Exact outputs are included below "
            "for direct review. The format check is a simple objective check and "
            "is not presented as a complete semantic quality score."
        ),
        "",
        "| Prompt | FP16 format check | 4-bit format check |",
        "|---:|---|---|",
    ]

    for fp_item, q_item in zip(
        fp16["prompts"],
        quantized["prompts"],
        strict=True,
    ):
        prompt_id = int(fp_item["id"])

        lines.append(
            f"| {prompt_id} | "
            f"{format_compliance(prompt_id, fp_item['response'])} | "
            f"{format_compliance(prompt_id, q_item['response'])} |"
        )

    for fp_item, q_item in zip(
        fp16["prompts"],
        quantized["prompts"],
        strict=True,
    ):
        prompt_id = fp_item["id"]

        lines.extend(
            [
                "",
                f"## Prompt {prompt_id}",
                "",
                "**Prompt**",
                "",
                html.escape(fp_item["prompt"]),
                "",
                (
                    f"### FP16 output — "
                    f"{fp_item['tokens_per_second']} tokens/sec"
                ),
                "",
                f"<pre>{html.escape(fp_item['response'])}</pre>",
                "",
                (
                    f"### 4-bit NF4 output — "
                    f"{q_item['tokens_per_second']} tokens/sec"
                ),
                "",
                f"<pre>{html.escape(q_item['response'])}</pre>",
            ]
        )

    REPORT_PATH.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print(f"Report created: {REPORT_PATH}")


if __name__ == "__main__":
    main()
