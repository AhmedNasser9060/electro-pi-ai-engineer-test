# Section 1 — Technical Notes

## Architecture

The implementation uses the LiveKit Agents Python SDK with an `AgentSession`.
Gemini is used as the real LLM, while LiveKit console text mode represents the
STT and TTS sides of the pipeline.

The agent has a customer-support persona and exposes a typed
`get_order_status(order_id: str)` function tool. Order data is mocked locally
so the demonstration is reproducible and does not depend on an external
database.

The agent is instructed not to invent order information. When an order-status
question is received, the LLM invokes the tool and uses its result to prepare
the final response. Unknown order IDs are handled explicitly.

## Barge-in and interruption handling

For a production voice implementation, I would add a real STT and TTS provider
and enable voice activity detection and turn detection.

When user speech begins while the agent is speaking, the active TTS output
should be cancelled or muted immediately. The current generated response should
also be cancelled so the agent does not continue producing an outdated answer.

Only completed user and assistant turns should be committed to the conversation
history. Partial transcripts can be retained temporarily, but they should not
be treated as final until the turn detector confirms the end of speech.

Tool calls require extra care during interruption. Read-only tools may finish
in the background, but tools that change state should be cancelled when
possible or designed to be idempotent.

## Adding a second tool safely

A possible second tool would be:

`cancel_order(order_id: str, reason: str) -> str`

Its schema should require a non-empty order ID and a validated cancellation
reason. Invalid inputs should produce a structured error instead of raising an
unhandled exception.

Because cancellation changes system state, the agent should ask the user for
explicit confirmation before calling it. The backend should also authenticate
the caller, verify order ownership, enforce cancellation rules, use a timeout,
and make the operation idempotent.

Expected failures such as an unknown order, an already delivered order, a
network timeout, or a backend error should be caught and converted into safe,
user-friendly results. Internal stack traces or credentials must never be
returned to the user.

## Current limitations

- STT and TTS are represented by console text I/O.
- Order information is stored in an in-memory mock dictionary.
- The demo runs locally without a LiveKit Cloud room.
- The cancellation tool is described but not implemented because it is outside
  the minimum required task.
