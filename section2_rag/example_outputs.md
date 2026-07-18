# Section 2 — Example RAG Outputs

These outputs were produced by the implemented RAG pipeline using the
QuickBite Markdown document set.

## Example 1 — Refund duration

**Question**

How long does a card refund normally take?

**Retrieval**

- 0.591 — `payments.md#chunk-4`
- 0.493 — `support.md#chunk-7`
- 0.458 — `payments.md#chunk-3`

**Answer**

When an eligible card or mobile-wallet refund is approved, it normally appears
within five to ten business days [payments.md#chunk-4]. The exact time depends
on the payment provider and the customer's bank [payments.md#chunk-4].

---

## Example 2 — Order cancellation

**Question**

When can I cancel an order without a fee?

**Retrieval**

- 0.600 — `orders.md#chunk-2`
- 0.478 — `orders.md#chunk-1`
- 0.427 — `payments.md#chunk-3`

**Answer**

A customer may cancel an order without a fee only while its status is Pending
[orders.md#chunk-2].

---

## Example 3 — No relevant context

**Question**

What is the salary of the QuickBite CEO?

**Retrieval**

- 0.517 — `payments.md#chunk-3`
- 0.514 — `orders.md#chunk-1`
- 0.506 — `payments.md#chunk-4`

**Answer**

I could not find relevant information in the provided documents.

## Observed result

The relevance threshold of `0.55` accepted the two supported questions and
rejected the unsupported CEO salary question.
