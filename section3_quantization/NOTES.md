# Section 3 — Technical Notes

## Approach

The benchmark uses `Qwen/Qwen2.5-1.5B-Instruct` in two configurations:

1. FP16 using PyTorch half precision.
2. 4-bit NF4 using bitsandbytes with double quantization and FP16 compute.

Both configurations use the same tokenizer, system prompt, five fixed prompts,
deterministic generation settings, and maximum output-token limit.

Measurements are real runtime measurements from an NVIDIA GeForce RTX 4060
with 8 GB of VRAM.

## Observed result

FP16 achieved an average throughput of 21.241 tokens per second with a maximum
measured peak GPU allocation of 2.894 GiB.

The 4-bit NF4 version achieved 12.538 tokens per second with a maximum measured
peak GPU allocation of 1.113 GiB.

The 4-bit model therefore reduced peak GPU memory by approximately 61.5%.
However, it was approximately 41% slower in this environment.

This demonstrates that quantization primarily improves memory efficiency.
Speed depends on the GPU, kernels, batch size, sequence length, software
versions, and dequantization overhead.

## Output quality

The same five prompts were run for both configurations. Exact responses are
preserved in `RESULTS.md` and `benchmark_results.json`.

A simple format-compliance check is included in the report, but no unsupported
numerical quality score was invented. Semantic quality should be assessed by
comparing correctness, coherence, instruction following, and missing details
in the saved responses.

## GPTQ or AWQ versus bitsandbytes

I would use bitsandbytes during development and experimentation because it can
quantize a Hugging Face model during loading and requires little preparation.

For a production GPU deployment, I would consider GPTQ or AWQ when I need a
persistent pre-quantized model artifact, repeatable startup behavior, and an
inference runtime optimized for that quantization format.

AWQ or GPTQ may be preferable when the serving stack supports optimized
quantized kernels and predictable model packaging is more important than the
flexibility of loading and quantizing the original model dynamically.

## GGUF versus GPU-focused formats

I would choose GGUF when deployment targets CPU inference, laptops, edge
devices, or environments built around llama.cpp-compatible runtimes.

GGUF is useful when portability and low-resource CPU execution are more
important than maximum throughput from a CUDA inference server.

For a dedicated NVIDIA production server, I would first benchmark an optimized
GPU serving runtime and a suitable GPU quantization format.

## Limitations

- Measurements were taken on one Windows machine and one RTX 4060.
- The benchmark uses batch size one.
- The prompts are short and limited to five examples.
- Throughput may differ for longer contexts or concurrent requests.
- Model files remain in their original Hugging Face cache format; 4-bit
  quantization is applied during model loading.
