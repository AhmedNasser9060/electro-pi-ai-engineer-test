import argparse
import gc
import json
import platform
import time
from pathlib import Path
from typing import Any

import psutil
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)


MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
SECTION_DIR = Path(__file__).resolve().parent
PROMPTS_PATH = SECTION_DIR / "prompts.json"
RESULTS_PATH = SECTION_DIR / "benchmark_results.json"

MAX_NEW_TOKENS = 128
SYSTEM_PROMPT = (
    "You are a concise and accurate AI assistant. "
    "Follow the user's requested format."
)


def gib(value: int | float) -> float:
    return round(float(value) / (1024**3), 3)


def process_ram_gib() -> float:
    process = psutil.Process()
    return gib(process.memory_info().rss)


def gpu_snapshot() -> dict[str, float]:
    free_bytes, total_bytes = torch.cuda.mem_get_info()

    return {
        "allocated_gib": gib(torch.cuda.memory_allocated()),
        "reserved_gib": gib(torch.cuda.memory_reserved()),
        "free_gib": gib(free_bytes),
        "total_gib": gib(total_bytes),
    }


def load_prompts() -> list[dict[str, Any]]:
    with PROMPTS_PATH.open("r", encoding="utf-8-sig") as file:
        prompts = json.load(file)

    if len(prompts) != 5:
        raise RuntimeError("prompts.json must contain exactly five prompts.")

    return prompts


def prepare_inputs(tokenizer: Any, prompt: str) -> dict[str, torch.Tensor]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        add_special_tokens=False,
    )

    return {
        name: tensor.to("cuda")
        for name, tensor in inputs.items()
    }


def generate_response(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int,
) -> dict[str, Any]:
    inputs = prepare_inputs(tokenizer, prompt)
    input_token_count = inputs["input_ids"].shape[1]

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    started_at = time.perf_counter()

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    torch.cuda.synchronize()
    elapsed_seconds = time.perf_counter() - started_at

    generated_ids = output[0, input_token_count:]
    generated_token_count = int(generated_ids.shape[0])

    response_text = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    ).strip()

    tokens_per_second = (
        generated_token_count / elapsed_seconds
        if elapsed_seconds > 0
        else 0.0
    )

    return {
        "response": response_text,
        "input_tokens": int(input_token_count),
        "generated_tokens": generated_token_count,
        "elapsed_seconds": round(elapsed_seconds, 4),
        "tokens_per_second": round(tokens_per_second, 3),
        "peak_gpu_memory_gib": gib(
            torch.cuda.max_memory_allocated()
        ),
        "process_ram_gib": process_ram_gib(),
    }


def build_model(mode: str) -> Any:
    common_arguments = {
        "device_map": {"": 0},
        "low_cpu_mem_usage": True,
    }

    if mode == "fp16":
        return AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.float16,
            **common_arguments,
        )

    if mode == "4bit":
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        return AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config=quantization_config,
            dtype=torch.float16,
            **common_arguments,
        )

    raise ValueError(f"Unsupported mode: {mode}")


def run_mode(
    mode: str,
    tokenizer: Any,
    prompts: list[dict[str, Any]],
) -> dict[str, Any]:
    print(f"\n{'=' * 60}")
    print(f"Starting benchmark mode: {mode}")
    print(f"{'=' * 60}")

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    ram_before_load = process_ram_gib()
    gpu_before_load = gpu_snapshot()

    load_started_at = time.perf_counter()
    model = build_model(mode)
    model.eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_started_at

    ram_after_load = process_ram_gib()
    gpu_after_load = gpu_snapshot()

    print(f"Model loaded in {load_seconds:.2f} seconds")
    print(
        "GPU allocated after load: "
        f"{gpu_after_load['allocated_gib']} GiB"
    )

    print("Running warm-up generation...")

    generate_response(
        model=model,
        tokenizer=tokenizer,
        prompt="Reply with the single word: ready",
        max_new_tokens=8,
    )

    prompt_results: list[dict[str, Any]] = []
    peak_process_ram = ram_after_load

    for item in prompts:
        prompt_id = item["id"]
        prompt = item["prompt"]

        print(f"\nRunning prompt {prompt_id}/5...")

        result = generate_response(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=MAX_NEW_TOKENS,
        )

        peak_process_ram = max(
            peak_process_ram,
            result["process_ram_gib"],
        )

        prompt_results.append(
            {
                "id": prompt_id,
                "prompt": prompt,
                **result,
            }
        )

        print(
            f"Generated {result['generated_tokens']} tokens "
            f"at {result['tokens_per_second']} tokens/sec"
        )

    average_tokens_per_second = sum(
        item["tokens_per_second"]
        for item in prompt_results
    ) / len(prompt_results)

    maximum_peak_gpu = max(
        item["peak_gpu_memory_gib"]
        for item in prompt_results
    )

    result = {
        "mode": mode,
        "load_seconds": round(load_seconds, 3),
        "ram_before_load_gib": ram_before_load,
        "ram_after_load_gib": ram_after_load,
        "ram_load_delta_gib": round(
            ram_after_load - ram_before_load,
            3,
        ),
        "peak_process_ram_gib": peak_process_ram,
        "gpu_before_load": gpu_before_load,
        "gpu_after_load": gpu_after_load,
        "maximum_peak_gpu_memory_gib": maximum_peak_gpu,
        "average_tokens_per_second": round(
            average_tokens_per_second,
            3,
        ),
        "prompts": prompt_results,
    }

    del model
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(3)

    return result


def save_results(results: dict[str, Any]) -> None:
    with RESULTS_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2,
        )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["both", "fp16", "4bit"],
        default="both",
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    prompts = load_prompts()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    modes = (
        ["fp16", "4bit"]
        if args.mode == "both"
        else [args.mode]
    )

    results: dict[str, Any] = {
        "model": MODEL_ID,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "pytorch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "gpu_total_memory_gib": gib(
                torch.cuda.get_device_properties(0).total_memory
            ),
        },
        "modes": {},
    }

    for mode in modes:
        results["modes"][mode] = run_mode(
            mode=mode,
            tokenizer=tokenizer,
            prompts=prompts,
        )

        save_results(results)

    print("\nBenchmark completed successfully.")
    print(f"Results saved to: {RESULTS_PATH}")

    for mode, result in results["modes"].items():
        print(
            f"- {mode}: "
            f"{result['average_tokens_per_second']} tokens/sec, "
            f"{result['maximum_peak_gpu_memory_gib']} GiB peak GPU"
        )


if __name__ == "__main__":
    main()
