# Section 3 — Quantization Benchmark Results

## Environment

- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- GPU: `NVIDIA GeForce RTX 4060`
- GPU memory: `7.995 GiB`
- Python: `3.11.9`
- PyTorch: `2.11.0+cu130`
- CUDA used by PyTorch: `13.0`

## Summary

| Mode | Peak GPU memory | Average throughput | Load time | Peak process RAM |
|---|---:|---:|---:|---:|
| FP16 | 2.894 GiB | 21.241 tokens/sec | 767.308 sec | 1.663 GiB |
| 4-bit NF4 | 1.113 GiB | 12.538 tokens/sec | 3.178 sec | 1.704 GiB |

## Observed trade-off

The 4-bit NF4 model reduced peak GPU memory by **61.5%** compared with FP16.
On this RTX 4060 and software configuration, its average throughput changed by **-41.0%**.

This benchmark shows that lower precision does not automatically guarantee higher speed. The quantized model used much less GPU memory, while bitsandbytes dequantization overhead made generation slower in this specific environment.

## Qualitative comparison

Both modes used the same five prompts, deterministic generation, and the same maximum-token limit. Exact outputs are included below for direct review. The format check is a simple objective check and is not presented as a complete semantic quality score.

| Prompt | FP16 format check | 4-bit format check |
|---:|---|---|
| 1 | Pass | Review |
| 2 | Review | Review |
| 3 | Review | Review |
| 4 | Pass | Pass |
| 5 | Pass | Pass |

## Prompt 1

**Prompt**

Explain retrieval-augmented generation to a junior software engineer in exactly three concise sentences.

### FP16 output — 21.046 tokens/sec

<pre>Retrieval-Augmented Generation (RAG) is an approach that combines machine learning models with external knowledge sources like databases or search engines. It allows for generating text by first retrieving relevant information from these sources, then using this data to inform the model&#x27;s output. This method enhances generative models&#x27; ability to produce coherent and contextually appropriate responses.</pre>

### 4-bit NF4 output — 12.643 tokens/sec

<pre>Retrieval-Augmented Generation is a technique where a model first retrieves relevant information from external knowledge sources, such as databases or semantic web services, before generating new text. This approach enhances the quality of generated content by leveraging pre-existing data.</pre>

## Prompt 2

**Prompt**

Write a Python function with type hints that checks whether an order ID is a non-empty string containing digits only. Include one short usage example.

### FP16 output — 21.167 tokens/sec

<pre>```python
def validate_order_id(order_id: str) -&gt; bool:
    &quot;&quot;&quot;
    Checks if the provided order ID is a non-empty string consisting solely of digits.
    
    Args:
        order_id (str): The order ID to be validated.

    Returns:
        bool: True if the order ID is valid, False otherwise.
    &quot;&quot;&quot;
    return isinstance(order_id, str) and order_id.isdigit() and len(order_id) &gt; 0

# Usage example
if __name__ == &quot;__main__&quot;:
    test_order_ids = [&quot;12345&quot;, &quot;abcde&quot;, &quot;&quot;, &quot;98765&quot;]</pre>

### 4-bit NF4 output — 12.416 tokens/sec

<pre>```python
from typing import TypeVar, Protocol

# Define a protocol for checking if a value is a string of digits
OrderIDProtocol = TypeVar(&quot;OrderIDProtocol&quot;, bound=&quot;str&quot;)

def is_order_id(order_id: OrderIDProtocol) -&gt; bool:
    &quot;&quot;&quot;
    Checks if the provided order ID is a non-empty string consisting solely of digits.
    
    Parameters:
        order_id (str): The order ID to check.

    Returns:
        bool: True if the order ID meets the criteria, False otherwise.
    &quot;&quot;&quot;
    return isinstance(order_id, str) and order_id.isdigit() and len(order_id)</pre>

## Prompt 3

**Prompt**

A service handles 120 requests per minute. Its capacity is increased by 25 percent. Calculate the new capacity and briefly show the reasoning.

### FP16 output — 21.329 tokens/sec

<pre>To calculate the new capacity after increasing it by 25%, we first need to determine what 25% of the original capacity is, then add that amount to the original capacity.

The original capacity is 120 requests per minute.

First, let&#x27;s find out how much 25% of 120 is:
\[ \text{Increase} = 120 \times \frac{25}{100} = 120 \times 0.25 = 30 \]

Now, we add this increase to the original capacity:
\[ \text{New Capacity}</pre>

### 4-bit NF4 output — 12.638 tokens/sec

<pre>To calculate the new capacity after increasing it by 25%, follow these steps:

1. **Determine the original capacity**: The original capacity of the service is given as 120 requests per minute.

2. **Calculate the increase in capacity**:
   - A 25% increase on 120 requests can be calculated as \( 120 \times 0.25 = 30 \) additional requests per minute.

3. **Add the increase to the original capacity**:
   - New capacity = Original capacity + Increase
   - New capacity = 120 + 3</pre>

## Prompt 4

**Prompt**

Summarize this policy in two bullet points: Customers may cancel without a fee only while an order is pending. After acceptance, cancellation requires support review.

### FP16 output — 21.316 tokens/sec

<pre>- Customers can cancel orders without charge during the pending status.
- Cancellations after order acceptance require approval by customer support.</pre>

### 4-bit NF4 output — 12.465 tokens/sec

<pre>- Customers can cancel orders without charge during the pending status.
- Cancellations after order acceptance require a support review before being processed.</pre>

## Prompt 5

**Prompt**

Give three practical recommendations for deploying a small language model as a production API with limited GPU memory.

### FP16 output — 21.348 tokens/sec

<pre>1. **Use Model Compression Techniques**: Utilize techniques like pruning, quantization, or knowledge distillation to reduce the size of your model without significantly compromising its performance. This is crucial when working within limited GPU memory constraints.

2. **Optimize Input Data Preprocessing**: Ensure that your input data preprocessing steps are efficient and do not consume excessive GPU resources. For instance, if you&#x27;re using image processing models, consider preloading images into RAM rather than loading them one by one during inference.

3. **Implement Batch Processing**: Instead of processing each request individually, batch multiple requests together before sending them to the model. This reduces the overhead</pre>

### 4-bit NF4 output — 12.528 tokens/sec

<pre>1. **Optimize Model Architecture**: Start by optimizing your model architecture to reduce its size without compromising performance. Techniques like pruning, quantization, or using smaller models that can be adapted to fit within the available GPU memory.

2. **Use Efficient Inference Methods**: Implement efficient inference methods such as dynamic batching, which allows you to process data in smaller chunks rather than loading entire batches into memory at once. This reduces the amount of data transferred between the CPU and GPU.

3. **Implement Batch Processing**: Design your API to handle batch processing where possible. This means accepting multiple requests simultaneously and processing them together on the GPU. This approach</pre>
