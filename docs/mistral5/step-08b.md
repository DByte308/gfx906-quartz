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

### Step 08b passed

Merged local `main` in `20c0fbf`. The shared chat helpers landed first in
`8bdafa0`, followed by the Mistral dialect, server wiring and CPU tests in
`1fb230d`. All five gates passed with one server start and one weight load.

#### Template review and normalization

I checked `refs/pr/48` (`8fa8013`) against the 115-line v15 template in
`NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf`. Line numbers below
are one-based in `tokenizer.chat_template`.

- **Lines 2–7 and 37.** The default is `high`. The only accepted template values
  are `low`, `high` and `max`. The API maps `none/off/minimal/low` to `low`,
  `medium/high` to `high` and `xhigh/max` to `max`. Explicit
  `enable_thinking=false` requests `low`. There is no disabled setting.
- **Lines 9, 106 and 115.** Pass the vocabulary's BOS `<s>` (1) and EOS
  `</s>` (2) to Jinja. Every assistant turn ends in EOS, including calls.
  The template ends with the message loop. The model opens its own `[THINK]`.
- **Lines 12–31 and 112–113.** Fold developer instructions into system,
  collect system messages in order and join them with a blank line into one
  leading message. Preserve typed text and thinking blocks.
- **Lines 39–48, 52–70 and 73–75.** Only users and assistants without calls
  advance alternation, starting with a user. Leave calls and results in place.
  Merge adjacent users or adjacent plain assistants with a blank line, keeping
  block order. For a leading plain assistant or a repeated counted role
  separated by tool history, insert only the missing role. An empty user
  string is legal (54–55). A missing assistant needs one space (74–75).
- **Lines 54–55 and 74–90.** Normalize null content to an empty string.
  Drop an empty plain assistant, keep an empty assistant with calls, and turn
  returned `reasoning_content` into a leading thinking block before the answer.
- **Lines 33–35 and 92–110.** Let Jinja serialize the tool list and object
  arguments. Preserve JSON argument strings verbatim, including spacing.
  The template turns an empty argument string into `{}`. Each call has its own
  `[TOOL_CALLS]name[ARGS]{…}`. Tool text goes inside `[TOOL_RESULTS]` and
  `[/TOOL_RESULTS]`. OpenAI call IDs stay in the API.

The `nemochonk` registration uses `Mistral`. Both response paths use the same
incremental parser. It keeps `[THINK]` and `[/THINK]` (34, 35) and, with tools,
`[TOOL_CALLS]` and `[ARGS]` (9, 32). It emits reasoning and answer text as they
arrive, then emits complete calls in order at close. JSON boundaries determine
where a call ends, including quoted markers and nested objects. Malformed or
truncated suffixes stay visible as text. Neither the template nor the observed
calls used PR #48's `[CALL_ID]` or `[TOOL_CONTENT]`. No vision changes.
The GGUF declares `tekken-num3`, already registered in `595b004`. No plain
`tekken` fallback or tokenizer edit was needed. Escaping quoted tags now
preserves their opening character, including `[`.

#### Gate 1 — rendering

I ran llama.cpp `574eca8`'s C++ Jinja lexer, parser and runtime directly
with the GGUF template, vocabulary BOS/EOS pieces and the same input objects
as Quartz. I compared the bytes and every ID from
`llama_tokenize(add_special=false, parse_special=true)` with the server's
`Engine.render` and `tokenize_chat`. The tool below was also used for HTTP.

```python
weather = {"type": "function", "function": {
    "name": "weather", "description": "Return the temperature in Celsius for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}
messages = [
    {"role": "system", "content": "Be concise."},
    {"role": "user", "content": "Please help with the weather."},
    {"role": "assistant", "content": "I can check."},
    {"role": "assistant", "content": None, "tool_calls": [
        {"type": "function", "id": "call_1", "function": {
            "name": "weather", "arguments": '{"city":"Paris"}'}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "17 C"},
    {"role": "user", "content": "Summarize."}]
```

With `tools=[weather]` and `add_generation_prompt=True`, all **110/110 IDs**
matched at each of `low`, `high`, `max` and omitted effort (518, 519, 518 and
519 bytes respectively). Two more comparisons passed, covering two calls with
object and empty arguments, non-ASCII text and two results (110 IDs), and
typed thinking/text (39 IDs). All 16 text controls encoded as ordinary text
when quoted by a user. The reference harness built in 3.62 s. The comparison
took 1.277 s including 0.449 s for llama.cpp.

#### Gates 2–4 — HTTP

One `quartz_server.py` process, TP2, P2P, MTP on, context 8192. The only
listener was `127.0.0.1:18872`. Weight loading took 20.755 s and the server
was ready in 22.0 s. The ten requests took 4.588 s together. These are the
request bodies for `POST /v1/chat/completions`. The result request used the
first call's actual response message unchanged, including its reasoning.

```python
def body(prompt, effort="low", stream=False, tools=False):
    rows = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    req = dict(model="quartz-nano-official", temperature=0, max_tokens=512,
               return_tokens=True, stream=stream, reasoning_effort=effort, messages=rows)
    if tools:
        req["tools"] = [weather]
    return req

plain = "Reply with exactly the word ORANGE."
math = "What is 17 times 23? Answer with just the number."
one = "Use the weather tool to get the current temperature in Paris."
two = "Call the weather tool twice in this turn, once for Paris and once for Tokyo. Make both calls now."
followup = [{"role": "user", "content": one}, first_response["choices"][0]["message"],
            {"role": "tool", "tool_call_id": "call_c6564366fc9e4ec9ab95b858", "content": "17 C"}]
```

All returned HTTP 200. Timings are client wall time in ms, in request order.
The reasoning column gives the character count of `reasoning_content`.

| Request | Shortened answer or calls | Finish | Reasoning | IDs | ms |
| --- | --- | --- | ---: | ---: | ---: |
| `body(plain)` | `ORANGE` | stop | 48 | 15 | 211.2 |
| `body(plain, stream=True)` | `ORANGE` | stop | 48 | 15 | 166.8 |
| `body(math, "high")` | `391` | stop | 78 | 32 | 382.0 |
| `body(math, "high", True)` | `391` | stop | 78 | 32 | 347.0 |
| `body(math)` | `391` | stop | 70 | 25 | 291.9 |
| `body(math, "none")` | `391` | stop | 70 | 25 | 248.4 |
| `body(one, tools=True)` | `weather` with `{"city": "Paris"}` | tool_calls | 123 | 36 | 441.5 |
| `body(followup, tools=True)` | `The current temperature in Paris is **17°C**.` | stop | 66 | 29 | 300.6 |
| `body(two, tools=True)` | `weather` for Paris, then Tokyo | tool_calls | 383 | 104 | 1110.8 |
| `body(two, stream=True, tools=True)` | same two calls | tool_calls | 383 | 104 | 1079.9 |

The raw traces contained `[THINK]…[/THINK]` in all ten cases. The enclosed
text matched the reasoning field exactly and the answer was separate.
`none` and `low` gave identical prompts and generated IDs. Greedy whole and
SSE responses matched in text and IDs for all three pairs, including both
calls. Each SSE stream finished with `[DONE]`. The two-call suffix was exactly
`[TOOL_CALLS]weather[ARGS]{"city": "Paris"}[TOOL_CALLS]weather[ARGS]{"city": "Tokyo"}`.
Arguments decoded as JSON objects and IDs were distinct, with SSE indices
0 and 1. The result prompt reproduced the first prompt and raw reply followed
by `</s>[TOOL_RESULTS]17 C[/TOOL_RESULTS]` byte for byte.

#### Gate 5 — other dialects and cleanup

No prior server dialect suite was present. The five new CPU tests in
`tests/python/test_mistral_dialect.py` passed in 0.085 s wall time. They
include every split point and character-at-a-time delivery, a quoted tool
marker, invalid JSON, a truncated second call, normalization and effort aliases.

Compared with the pre-change server at `20c0fbf`, all 15 real GGUF renders
matched in text and IDs. The five cases per model used high, none, low, a
tool exchange and quoted controls. Qwen4 matched at 56/57/56/222/33 IDs
(0.536 s). Qwen3.8 matched at 84/48/72/363/62 and Inkling at 42/42/42/147/35
(0.895 s combined). All tests were under five minutes.

Stopped the server and verified the port closed. Both MI50s stayed capped at
110 W and returned to their initial VRAM usage (10,911,744 and 10,891,264
bytes), 0% busy and no KFD processes.
