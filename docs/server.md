# Server

`quartz/server/quartz_server.py` is an OpenAI-compatible HTTP server. Every
request joins the engine's queue. Concurrent requests batch continuously: the ones
that are decoding share their rounds, 2-3 on Qwen3.8 and up to 8 on Inkling and Qwen4,
and a new one joins between rounds ([concurrent serving](concurrent-serving.md)).

## Endpoints

| Method | Path | |
|:---|:---|:---|
| `POST` | `/v1/chat/completions` | Chat, with tools, images and streaming |
| `POST` | `/v1/completions` | Plain text, or a list of token ids as `prompt` |
| `GET` | `/v1/models` | The loaded model, id `quartz-<general.name>` (slugged), the same rule for every architecture |
| `GET` | `/health`, `/v1/health` | Liveness |
| `GET` | `/stats` | The monitor: model, the run label, in-flight, live rates, the context window's fill, last request, totals, cards, host |
| `GET` | `/`, `/static/<file>` | The web UI, from `quartz/server/web/` |

With a key set (`QZ_API_KEY_FILE` / `QZ_API_KEY`, see
[configuration](configuration.md)), every endpoint above but the two liveness paths asks
for it: `Authorization: Bearer <key>`, with `X-API-Key` accepted as the plain form. A
request without it is a 401 that never reaches the engine, and a POST is denied before
its body is read, so that connection closes. With no key set the server answers every
request, as it always did.

A 401 answers with both `WWW-Authenticate: Bearer realm="quartz"` and
`WWW-Authenticate: Basic realm="quartz"`. **HTTP Basic is accepted as a third form** — the
key as the password, the user name not compared — because a browser cannot put a bearer
header on a page load: it asks once and then sends the credential with every request the
page makes, its document, its scripts, its `fetch` calls. A credential that is not base64,
or carries no separating colon, is a 401. The password is compared in constant time, like
the bearer token, and never appears in a log line. Over plain http the credential crosses
the network in base64, exactly as a bearer token does: both want a tunnel or TLS beyond a
trusted network.

## Web UI

`GET /` answers `quartz/server/web/index.html`, `GET /static/<file>` a file from that same
directory: the server serves its own UI, so a container that mounts the tree needs no
second mount. The type comes from the extension, every file answer carries
`Cache-Control: no-store`, and a directory is never listed. The request path is unquoted,
`..` is refused, and the resolved path has to stay inside `web/` — a symlink out of it
answers 404. The UI is not a liveness path, so the key is asked for in front of it like in
front of every endpoint. Nothing here touches the engine, and no rebuild is needed: the UI
is Python-side work laid next to the server file.

## Monitor

`GET /stats` answers the numbers a monitor needs, as JSON, **without touching the engine**: a
monitor read must never be the reason a generating model pauses.

| Field | Notes |
|:---|:---|
| `model` | `id`, `arch`, `name`, `max_ctx`, `vision`, `dspine`. `vision` is the **live** state: true when a `--mmproj` projector is attached, true as well for an arch that carries its own encoder in at load. The projector is attached **after** the model info was read, so the load-time info snapshot alone reads false on a server that does serve pictures — the field follows the server's own attach flag, not the snapshot, and a UI has no reason to guess the capability from the model's name |
| `run`, `trace_dir`, `trace_files` | the run label: `QZ_RUN` when set, otherwise the `QZ_TRACE` directory's name — which run produced these traces — plus the directory and its five newest files |
| `in_flight`, `queued` | requests the engine is generating for. `queued` is `null`: the queue depth is not visible from Python and would want a scheduler accessor the server does not expose — it is answered null, not guessed |
| `live` | streams held, streams decoding, decode tok/s summed, per stream, and `progress_streams` (the `--progress` printer's own count). The counters are fed from the **emit callback**: `Progress` is only fed when `--progress` is on, and it is off by default — a monitor built on it alone watches an idling engine during a full run. A prefill is in no decode window, so `prefill_tps` and `tokens_per_round` are the **last request's** values and say so |
| `last` | the last request: prompt and generated rows, prefill and decode ms, cached rows, tokens per round, tok/s, stop reason, request id, time |
| `ctx` | the context window's fill: `used` (rows in use), `pct` (their share of the model's ceiling), `max_ctx` (that ceiling), `streams` (per in-flight request: `prompt_n`, `gen_n`, `tokens`) and `source` — `live` while requests run (summed over the streams the engine holds), `last` for the window of the **last finished** request, `null` when no request has run. A finished request's rows move to state the Python side cannot see (the parked sequences, the page table), so a live residency number wants a scheduler accessor the server does not expose: `source` names which of the two honest readings is on the screen, and no third number is invented. In the `last` reading the window is `prompt_n + cache_n + predicted_n`: `last.prompt_n` is the llama-server convention (rows **processed**, the prefix cache's rows subtracted), and a cached row occupies the window like a freshly prefilled one |
| `totals` | requests, prompt and generated rows, prefill and decode seconds, cache-hit rows, aborted, errors |
| `gpu` | per card: busy %, VRAM used/total in MiB, `temp_c` with its `temp_label`, every reading in `temps`, `power_cap_w` and `power_input_w`. Cards are counted by the **resolved** device path — the render nodes point at the same PCI device, and walking names counts every card twice |
| `host` | `mem_total_gb`, `mem_available_gb`, and this process's `rss_gb` (`VmRSS`), `locked_gb` (`VmLck`), `pinned_gb` (`VmPin`). The model's host footprint is **`rss_gb`** — 22,23 GB for a 35B MoE on the box this was measured on — because quartz maps its weights as ordinary file-backed pages: both lock counters read 0 there (the container's cgroup: `file 22,86 GB`, `unevictable 0`). They stay in the answer as the honest counters of locking, and 0 is the truth |
| `cpu` | `count` (cores), `load1/5/15`, and `pct` — the share of CPU time spent on work **between two reads** of `/proc/stat`. The counter is cumulative since boot, so a single read answers nothing and **the first read is `null`**: a polling monitor has a number from its second poll on, a one-shot `curl` does not. `load1` is reported beside it because the two answer different questions — CPU time over the poll interval against runnable tasks — and on a power-capped GPU box they diverge widely. Guest time is inside user time in the kernel's accounting and is not added again |
| `uptime_s`, `pid`, `lib` | seconds since the server started (a model load takes minutes), the pid, the library's file name |
| `key` | `{"set": true|false}` — the key's presence, never its value |

The power cap is read where the kernel puts it — `…/device/hwmon/hwmonN/power1_cap`, the only path that exists on the two-MI50 gfx906 box this was measured on, with `…/device/power_cap` as the older-name fallback — and the cap is a **soft** target: `power_input_w` measures above it in spikes (100 W cap, 158 W measured), so both are reported and neither stands for the other.

The temperature is chosen **by label**: `junction` (or `hotspot`) wins over `edge`, because
watchdog marks are junction numbers; with no such label, the highest reading, and its label is
named. Every reading stays in `temps`, because which sensor exists at all depends on the boot.
A number that is absent, unreadable, or a kernel `auto` is `null` — the monitor prints nothing
rather than a guess.

## Request fields

| Field | Notes |
|:---|:---|
| `messages`, `prompt` | Chat messages, or text / token ids for `/v1/completions` |
| `max_tokens`, `max_completion_tokens` | Default `--default-max-tokens` (`4096`) for chat, 16 for completions, also when null; `max_completion_tokens` wins when both are given; 0 or less is a 400. Capped by the context |
| `temperature`, `top_k`, `top_p`, `min_p`, `seed` | Sampling. `temperature 0` or `top_k 1` is greedy; otherwise `top_k` must be 1..64 |
| `stop` | String or list of strings |
| `response_format` | `json_schema` or `json_object` holds the answer to a JSON schema, see [Structured output](#structured-output); `text` changes nothing |
| `json_schema` | The schema on its own, as llama-server takes it |
| `stream` | Server-sent events, OpenAI format |
| `tools` | Rendered by the chat template; calls come back as `tool_calls`, without `tools` the call text stays in `content` |
| `reasoning_effort` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, in any case, on every model. Qwen3.8: `minimal`/`low` → `low`, `high`/`xhigh`/`max` → `xhigh`; Qwen4: `minimal`/`low` → `low`, `medium`/`high` → `high`, `xhigh`/`max` → `xhigh` (and `off`); NemoChonk: `none`/`minimal`/`low` → `low`, `medium`/`high` → `high`, `xhigh`/`max` → `max` (and `off` → `low`); Inkling takes the same names and also a number 0..0.99. `none` turns thinking off: the answer opens directly (NemoChonk has no off switch and thinks at `low`). Anything else is a 400 listing what the model takes. Default from `--reasoning-effort` |
| `thinking_budget_tokens`, `reasoning_budget` | Chat thinking limit for Qwen, Qwen4 and NemoChonk. Defaults to `--thinking-budget`. Use `-1` to disable or `0` to close immediately. Top-level fields override those in `chat_template_kwargs` |
| `chat_template_kwargs` | Passed to the template, e.g. `{"enable_thinking": false}` (thinking off; on NemoChonk, `low` effort); a `reasoning_effort` here wins, and is checked like the field above |
| `ignore_eos` | Keep generating past the end-of-answer token |
| `return_tokens` | Add the generated token ids to the response as `tokens` |

The thinking limit counts tokens inside the reasoning block. If the model
closes the block early, the answer continues in the same generation. At the
limit the server inserts the closing tag and continues once if there is room.
The overall output limit includes reasoning, the inserted tag and the answer.

With prefix caching enabled, Qwen4 MTP and NemoChonk can resume from the
last kept token even when a speculative round crosses the limit. Rebuild
`libquartz.so` for this optimization. Older libraries can still enforce the
budget but may need to prefill the reasoning again.

The `x-session-id` header names the conversation a request belongs to. It tags the
prefix cache's snapshots and the stored sequences, so concurrent sessions (an agent
and its subagents) do not evict each other. Without it the server derives a tag from
the start of the prompt.

Accepted but not applied: `presence_penalty`, `frequency_penalty`,
`repeat_penalty`, `typical_p`, `dry_multiplier`, `xtc_probability`,
`logit_bias` and `grammar`. Without XGrammar this also applies to `json_schema`
and structured `response_format` requests. A non-neutral value adds a
`quartz_note` to the response or the last chunk when streaming.

## Structured output

Build with **`make -j24 XGRAMMAR=1`** to enforce schemas on Qwen3.8, Qwen4,
Inkling-2 and NemoChonk. The first enabled build fetches XGrammar v0.2.9
and its pinned DLPack headers into `build/`. The default `make` stays offline.
When using the default library or an older library, check `quartz_note`
before relying on an answer's shape.

For a JSON object with any keys, send `"response_format": {"type": "json_object"}`.
For a specific shape, add a field like this to a chat or completion request.

```json
{
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "result",
      "schema": {
        "type": "object",
        "properties": {"count": {"type": "integer"}},
        "required": ["count"],
        "additionalProperties": false
      }
    }
  }
}
```

The engine masks invalid tokens on the GPUs before greedy selection or sampling.
A speculative draft can only be accepted if it agrees with the masked target
pick. Requests with schemas run one at a time. Other requests can still batch
with each other.

- Thinking stays free text. The schema starts after the natural close or the
  thinking budget. With `tools` the model may call a tool instead, unless
  `tool_choice` is `none`.
- Check `finish_reason` before parsing the answer. `length` signals a token
  limit and `stop_string` signals a user-supplied stop string. Either can
  truncate the JSON. An answer that finishes naturally reports `stop`.
- Declared properties appear in schema order. With named properties,
  omit `additionalProperties` or set it to `false`. The server rejects
  free names alongside declared properties because an escaped key such
  as `"\u0061"` can alias `"a"` and bypass its type constraint.
- Every schema uses strict mode. An unsupported constraint gets HTTP 400
  with a reason. Unsupported combinations include a constraint beside
  `$ref`, `anyOf`, `oneOf`, `allOf`, `enum` or `const`, several members in
  `allOf`, overlapping branches in `oneOf`, `multipleOf` on a number,
  `pattern` or `format` together with a length or each other,
  `patternProperties` or `propertyNames` beside `properties` or each
  other, multiple patterns in `patternProperties` and `minProperties`
  above 1 on an object with free names. The engine also refuses `not`,
  `if`/`then`/`else`, `dependent*`, `contains`, `uniqueItems: true` and
  references outside the schema.
- An unknown `format` is ignored. A `pattern` must match the whole
  string, as if written `^...$`.

## Validation

A request the server refuses gets HTTP 400 with a JSON `error` body naming the
field, before anything is rendered or sent to the engine.

| Rule | |
|:---|:---|
| `Content-Length` | Required on a `POST`; not a number, negative or over 64 MiB is refused without reading the body (413 for the size), and the connection closes |
| Body | A JSON object: a list, a string, a number or null is a 400 |
| Numbers | `max_tokens`, `max_completion_tokens`, `temperature`, `top_k`, `top_p`, `min_p`, `seed`, `presence_penalty`, `frequency_penalty`, `repeat_penalty`, `typical_p`, `dry_multiplier`, `xtc_probability`: finite numbers, integers where they are counts; NaN, inf and booleans are refused |
| Ranges | `max_tokens` and `max_completion_tokens` at least 1, `thinking_budget_tokens` and `reasoning_budget` -1 or more, `temperature` >= 0, `0 < top_p <= 1`, `0 <= min_p <= 1`, `top_k` >= 0; `seed` any integer, negative for a random one |
| `messages` | A non-empty list of objects, each with a string `role` |
| `tools`, `chat_template_kwargs` | A list, an object |
| `stop` | A string or a list of strings |
| `response_format` | An object whose `type` is `text`, `json_object` or `json_schema`, the last with `json_schema.schema` |
| `prompt` | Text, a list of strings (the first one is used, noted in `quartz_note`), or token ids that are integers in `[0, vocab)` |
| Template | A template that refuses the request (an unsupported content part, a system message that is not first, an effort it does not know) is a 400 carrying the template's message |

Anything else that fails is a 500 with a short message and the traceback in the
server log, not a dropped connection.

## Responses

- Reasoning comes back in `reasoning_content`, separate from `content`.
- Tool calls are parsed from the output into `tool_calls` when the request has
  `tools`, with `finish_reason: "tool_calls"` when the model stopped on its own;
  without `tools` the call text stays in `content`, on both models. An answer cut
  at `max_tokens` keeps `length` and returns only the calls that were closed; a
  half-written call stays in `content`. Each architecture parses its own format
  (`quartz/server/dialects.py`).
- Tags a model writes about are not tags it uses. Control words in a message reach the
  model as plain text, and only real control tokens count in its answer. Qwen can quote with
  the real tokens: a tool call inside a code fence and a `</think>` in inline code stay text.
- A Qwen or NemoChonk turn that ends inside its thinking gets the thinking closed and goes
  on once, so that an answer comes; the log says so.
- Images must be base64 `data:` URLs and need `--mmproj`; otherwise HTTP 400. A
  request carries at most `QZ_IMG_CACHE` images (default 128), the size of the
  engine's image cache. Its encode and its generate hold the image lock together:
  another request's encode cannot evict them, and more than that in one request is a 400. Text-only
  requests do not wait on it. An image request is never sliced or batched.
  On NemoChonk a new image pauses the request that runs for the time of the encode; one that is
  still cached does not.
- `timings` follows llama-server: tokens from the prefix cache, prompt and
  decode counts, times and speeds.
- `usage.prompt_tokens_details.cached_tokens` is the number of prompt tokens put back
  from the prefix cache or the sequence store instead of being prefilled (the
  OpenAI field; for a sliced request, the request's first slice).
- A client that disconnects ends only its own request; the others keep running.
- Bad requests get HTTP 400, a body over the limit 413. If the engine fails
  mid-answer, a normal request gets HTTP 500 and a streaming one an `error` event
  before `[DONE]`. A device error is more than that: the engine ends the process,
  so the request in flight loses its connection, and the supervisor starts the
  server again ([troubleshooting](troubleshooting.md)).

## What stays per model

The architectures behave the same everywhere else. These come from the models
themselves, and from their templates in the GGUF:

- The template: Qwen3.8's needs a user message, and a system message when there is
  one comes first; it takes `reasoning_effort` as one of `xhigh` / `medium` /
  `low`. Qwen4's takes `xhigh` / `high` / `low` / `off`, NemoChonk's
  `max` / `high` / `low`. Inkling's takes the same names, mapped onto its own scale, and any
  number 0..0.99. A request a template refuses is a 400 with its message.
- Thinking off: `enable_thinking: false` in Qwen3.8's template, both
  `enable_thinking: false` and `reasoning_effort: off` in Qwen4's, `reasoning_effort:
  none` in Inkling's. The server sets whichever the template takes, so
  `enable_thinking: false` and `reasoning_effort: none` work on all three.
  NemoChonk's template cannot turn thinking off: both mean `low` there.
- The generated text: `<tool_call>` blocks for Qwen3.8 and Qwen4, `<|content_...|>`
  blocks for Inkling, each read by its own parser.
- `--drafter` runs DSpine/MTP rounds for Qwen3.8, DSpark rounds for Inkling, and
  DFlash2 rounds for Qwen4; the log line names them (`dspine` or `mtp`, `dspark` or
  `plain`, `dflash2-fused` / `dflash2-serial`). Without `--drafter`, Qwen4 runs its
  own MTP rounds unless `QZ_QWEN4_MTP=0` (`mtp`, else `plain`).

## Chat template

The template stored in the target GGUF, run with jinja2. Hugging Face
`{% generation %}` tags are treated as plain blocks.

## Traces

`QZ_TRACE=<dir>` writes one JSON file per request: the request, the rendered
prompt, the raw output with special tokens, the token ids, and flags for
answers that look wrong (cut short, thinking never closed, empty content,
unparsed tool call).

```bash
python3 quartz/server/quartz_trace.py <dir>          # list requests, * = flagged
python3 quartz/server/quartz_trace.py <file.json>    # one request
```
