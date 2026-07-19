import asyncio
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Generator

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)


MODEL_ID = os.getenv(
    "MODEL_ID",
    "Qwen/Qwen2.5-1.5B-Instruct",
)
MODEL_MODE = os.getenv("MODEL_MODE", "4bit").lower()
MAX_CONCURRENT_GENERATIONS = int(
    os.getenv("MAX_CONCURRENT_GENERATIONS", "1")
)

SYSTEM_PROMPT = (
    "You are a concise and accurate AI assistant. "
    "Answer clearly and do not invent facts."
)

tokenizer = None
model = None

generation_slots = threading.BoundedSemaphore(
    MAX_CONCURRENT_GENERATIONS
)


class GenerateRequest(BaseModel):
    prompt: str = Field(
        min_length=1,
        max_length=4000,
    )
    max_new_tokens: int = Field(
        default=128,
        ge=1,
        le=512,
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
    )


def load_model() -> None:
    global tokenizer, model

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for this deployment."
        )

    print(f"Loading model: {MODEL_ID}")
    print(f"Model mode: {MODEL_MODE}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    common_arguments = {
        "device_map": {"": 0},
        "low_cpu_mem_usage": True,
        "dtype": torch.float16,
    }

    if MODEL_MODE == "4bit":
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config=quantization_config,
            **common_arguments,
        )

    elif MODEL_MODE == "fp16":
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            **common_arguments,
        )

    else:
        raise RuntimeError(
            "MODEL_MODE must be either '4bit' or 'fp16'."
        )

    model.eval()

    print("Model loaded successfully.")
    print(
        "GPU allocated after load: "
        f"{torch.cuda.memory_allocated() / 1024**3:.3f} GiB"
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="Electro Pi LLM Inference API",
    version="1.0.0",
    lifespan=lifespan,
)


def prepare_inputs(prompt: str) -> dict[str, torch.Tensor]:
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": prompt,
        },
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
        key: value.to("cuda")
        for key, value in inputs.items()
    }


def generation_arguments(
    request: GenerateRequest,
) -> dict:
    inputs = prepare_inputs(request.prompt)

    arguments = {
        **inputs,
        "max_new_tokens": request.max_new_tokens,
        "do_sample": request.temperature > 0,
        "use_cache": True,
        "pad_token_id": tokenizer.eos_token_id,
    }

    if request.temperature > 0:
        arguments["temperature"] = request.temperature

    return arguments


def generate_sync(request: GenerateRequest) -> dict:
    with generation_slots:
        arguments = generation_arguments(request)
        input_tokens = arguments["input_ids"].shape[1]

        torch.cuda.synchronize()
        started_at = time.perf_counter()

        with torch.inference_mode():
            output = model.generate(**arguments)

        torch.cuda.synchronize()
        elapsed_seconds = time.perf_counter() - started_at

        generated_ids = output[0, input_tokens:]
        generated_tokens = int(generated_ids.shape[0])

        text = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        ).strip()

        tokens_per_second = (
            generated_tokens / elapsed_seconds
            if elapsed_seconds > 0
            else 0.0
        )

        return {
            "text": text,
            "model": MODEL_ID,
            "mode": MODEL_MODE,
            "generated_tokens": generated_tokens,
            "latency_seconds": round(
                elapsed_seconds,
                4,
            ),
            "tokens_per_second": round(
                tokens_per_second,
                3,
            ),
        }


def stream_sync(
    request: GenerateRequest,
) -> Generator[str, None, None]:
    with generation_slots:
        arguments = generation_arguments(request)

        streamer = TextIteratorStreamer(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            timeout=120.0,
        )

        arguments["streamer"] = streamer

        worker = threading.Thread(
            target=model.generate,
            kwargs=arguments,
            daemon=True,
        )

        worker.start()

        for text in streamer:
            if text:
                yield text

        worker.join()


@app.get("/")
def root() -> dict:
    return {
        "service": "Electro Pi LLM Inference API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health() -> dict:
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model": MODEL_ID,
        "mode": MODEL_MODE,
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
    }


@app.post("/generate")
async def generate(request: GenerateRequest) -> dict:
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded.",
        )

    return await asyncio.to_thread(
        generate_sync,
        request,
    )


@app.post("/generate-stream")
def generate_stream(
    request: GenerateRequest,
) -> StreamingResponse:
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded.",
        )

    return StreamingResponse(
        stream_sync(request),
        media_type="text/plain",
    )
