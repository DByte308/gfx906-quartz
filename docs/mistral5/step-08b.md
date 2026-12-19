# Step 08b: chat dialect and server

Phase D, stage 8. Plan: [mistral5-plan.md](../mistral5-plan.md), stage 8. Depends on step 08a.

## Brief

### Goal
`quartz_server.py` serves Mistral5 like the other models: chat, reasoning, tool calls, streaming,
through the GGUF's own chat template.

### Guide: PR #48 (`refs/pr/48`), reviewed piece by piece
Its server changes are in `quartz/server/quartz_server.py` and `dialects.py`, `quartz/tokapi.cpp`.
Take each piece only after checking it against the GGUF's Jinja template and the tokenizer:
- **Dialect** (`dialects.py`, a `Mistral` class next to `Qwen4` and `Inkling`): `[THINK]` …
  `[/THINK]` reasoning, `[TOOL_CALLS]name[ARGS]{json}` tool calls (check the exact form the
  template emits and the model produces, several calls in one turn), streaming parse, the
  output specials, where thinking opens.
- **Role normalization** for the template's strict alternation. PR #48 inserts placeholder
  `" "` turns and merges consecutive roles: keep only what the template actually requires, and
  prefer merging over inventing turns. Document each rule with the template line it serves.
- **Reasoning effort** names the template accepts (PR #48 maps to low/high/max: verify against
  the template).
- **Vision is out of scope** (stage 10, needs an mmproj): leave PR #48's image changes out.

### Gates (each ≤ 5 min; one server start)
1. **Template:** the rendered prompt of a system + user + assistant + tool-call + tool-result +
   user conversation equals llama.cpp's own rendering of the same messages from the GGUF
   (`llama-cli`/`llama-server` at `574eca8` or its Jinja path), token for token.
2. **Chat round trip** through `/v1/chat/completions`: plain answer, greedy, streamed and not
   streamed give the same text.
3. **Reasoning:** with effort high, `reasoning_content` holds the `[THINK]` part and `content`
   the answer; with effort low or none, as the template defines.
4. **Tool call:** a request with one tool gets a parsed `tool_calls` entry with valid JSON
   arguments; send the tool result back and get the final answer. Also two calls in one turn.
5. **Other models unaffected:** the server's existing dialect tests (if any) and a Qwen4 render
   check pass.

### Rules
The MI50s are free; leave them empty. Local commits only, no attribution lines, every test under
5 minutes. The server binds to 127.0.0.1 only.

### Report back (append below)
The dialect, each normalization rule with its template line, the gates with the exact requests
and responses (shortened), timings.

## Report

_(Codex appends here.)_
