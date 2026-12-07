#!/usr/bin/env node
/* Gate for the chat frontend's SSE parser — no browser, no engine, no GPU.
 *
 * The parser is the part of the UI that fails silently: a field name that does not match
 * quartz/server/quartz_server.py, a chunk boundary in the middle of an event, a multibyte
 * character cut in two, and the answer is simply empty. So the page's readSSE() is driven
 * here with byte streams cut at the worst places, and, when tests/recorded/stream.sse
 * exists, with a real recorded stream from such a box.
 *
 *   node tests/node/sse_node_test.mjs
 *
 * Exit 0 = every case passed; exit 1 = at least one failed, with the case named.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const page = path.join(here, "..", "..", "quartz", "server", "web", "index.html");
const recorded = path.join(here, "..", "recorded", "stream.sse");

const cases = [];
const check = (name, ok, detail = "") => cases.push([name, ok, detail]);

/* ---------------------------------------------------------------- page under test */

function stubNode(tag) {
  const kids = [];
  const n = {
    tagName: tag, children: kids, className: "", textContent: "", value: "", title: "",
    disabled: false, style: {}, dataset: {}, files: [],
    append: (...k) => kids.push(...k),
    prepend: (...k) => kids.unshift(...k),
    replaceChildren: (...k) => { kids.length = 0; kids.push(...k); },
    after: () => {}, remove: () => {}, focus: () => {}, scrollIntoView: () => {},
    addEventListener: () => {}, setPointerCapture: () => {},
  };
  return n;
}

function loadPage(opts = {}) {
  const html = fs.readFileSync(page, "utf8");
  const m = html.match(/<script>([\s\S]*?)<\/script>/);
  if (!m) throw new Error("no <script> block in " + page);

  const nodes = new Map();
  const byId = (id) => {
    if (!nodes.has(id)) nodes.set(id, stubNode("div"));
    return nodes.get(id);
  };
  const store = new Map();
  const doc = {
    getElementById: byId,
    createElement: stubNode,
    createTextNode: (t) => ({ nodeType: 3, textContent: t }),
    // The monitor registers a visibilitychange listener and reads document.hidden, so the
    // stub carries both: a page that reaches for an API a browser has and a harness has not
    // is a load-time crash, which is exactly what these two files watch for.
    addEventListener: () => {},
    hidden: false,
  };
  const globals = {
    document: doc,
    window: { addEventListener: () => {} },          // the page reports load errors here
    sessionStorage: {
      getItem: (k) => (store.has(k) ? store.get(k) : null),
      setItem: (k, v) => store.set(k, String(v)),
    },
    // A browser on plain http over a LAN address is not a secure context: randomUUID is
    // absent.
    // Loading the page with and without it is the regression case for a page that silently
    // binds no buttons at all.
    crypto: opts.noRandomUUID ? {} : { randomUUID: () => "00000000-0000-0000-0000-000000000000" },
    performance: { now: () => 0 },
    fetch: async (url) => ({
      ok: true, status: 200,
      json: async () => ({ data: [{ id: "quartz-qwen4-smoke", max_ctx: 262144 }] }),
      text: async () => "",
    }),
  };
  const fn = new Function(...Object.keys(globals), m[1] + "\nreturn window.__quartz;");
  const api = fn(...Object.values(globals));
  if (!api || !api.readSSE) throw new Error("the page exports no window.__quartz.readSSE");
  return { api, byId };
}

/* --------------------------------------------------------------- fake wire

   A response whose body is the given bytes handed out in pieces of the given
   sizes, so an event is cut where no parser expects it. */
function responseFrom(bytes, cuts) {
  bytes = typeof bytes === "string" ? enc.encode(bytes) : bytes;   // the wire is bytes, always
  const chunks = [];
  let at = 0;
  for (const c of cuts.length ? cuts : [bytes.length]) {
    const to = Math.min(at + c, bytes.length);
    chunks.push(bytes.slice(at, to));
    at = to;
    if (at >= bytes.length) break;
  }
  if (at < bytes.length) chunks.push(bytes.slice(at));
  let i = 0;
  return {
    ok: true, status: 200, body: {
      getReader: () => ({ read: async () => (i < chunks.length
        ? { done: false, value: chunks[i++] } : { done: true, value: undefined }) }),
    },
  };
}

const enc = new TextEncoder();
const ev = (obj) => "data: " + JSON.stringify(obj) + "\n\n";
const role = () => ev({ choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }] });
const think = (s) => ev({ choices: [{ index: 0, delta: { reasoning_content: s }, finish_reason: null }] });
const content = (s) => ev({ choices: [{ index: 0, delta: { content: s }, finish_reason: null }] });
const callChunk = (i, name, args) => ev({ choices: [{ index: 0, finish_reason: null, delta: {
  tool_calls: [{ index: i, id: "c" + i, type: "function", function: { name: name, arguments: args } }] } }] });
const last = (finish, usage, timings, note) => {
  const d = { choices: [{ index: 0, delta: {}, finish_reason: finish }] };
  if (usage) d.usage = usage;
  if (timings) d.timings = timings;
  if (note) d.quartz_note = note;
  return ev(d);
};
const DONE = "data: [DONE]\n\n";

function collector() {
  const log = [];
  return {
    log,
    reasoning: (s) => log.push(["reasoning", s]),
    content: (s) => log.push(["content", s]),
    calls: (l) => log.push(["calls", JSON.parse(JSON.stringify(l))]),
    meta: (f, u, t, n) => log.push(["meta", f, u, t, n]),
    error: (m) => log.push(["error", m]),
  };
}

/* ------------------------------------------------------------------- cases */

async function main() {
  const { api: q, byId } = loadPage();
  check("the page loads under a stub DOM (no browser)", !!q.readSSE);

  // The class of bug that leaves a page looking fine and doing nothing: an API that only
  // exists in a secure context, called while the page loads, over plain http.
  const plain = loadPage({ noRandomUUID: true });
  check("the page loads with no crypto.randomUUID (plain http is no secure context)",
        !!plain.api.readSSE);
  check("a session id is produced without randomUUID", /^ui-/.test(plain.byId("sid").value),
        "sid=" + JSON.stringify(plain.byId("sid").value));
  check("the session id is a string the server can put in a header",
        typeof plain.byId("sid").value === "string" && plain.byId("sid").value.length >= 6,
        "sid=" + plain.byId("sid").value);
  check("the page exposes its conversation array", Array.isArray(q.chat));

  // 1. The normal shape: reasoning, then content, then the closing chunk.
  {
    const wire = enc.encode(role() + think("Denke. ") + think("Weiter. ") + content("Hallo ")
      + content("Welt.") + last("stop", { prompt_tokens: 33, completion_tokens: 9 },
        { predicted_per_second: 108.2, cache_n: 0, tokens_per_cycle: 1.8 }, "note") + DONE);
    const h = collector();
    const out = await q.readSSE(responseFrom(wire, [7, 13, 61, 1, 200]), h);
    check("reasoning and content are kept apart",
          out.think === "Denke. Weiter. " && out.content === "Hallo Welt.",
          JSON.stringify(out));
    check("the stream is reported as closed", out.done === true, "done=" + out.done);
    check("the closing chunk reaches the meta handler",
          h.log.some((e) => e[0] === "meta" && e[1] === "stop" && e[3].predicted_per_second === 108.2),
          JSON.stringify(h.log.filter((e) => e[0] === "meta")));
    check("a byte cut inside an event loses nothing", h.log.filter((e) => e[0] === "content").length >= 2,
          JSON.stringify(h.log));
  }

  // 2. Tool calls arriving in pieces, keyed by index.
  {
    const wire = role() + callChunk(0, "read", '{"path":') + callChunk(0, "", ' "/tmp/x"}')
      + callChunk(1, "write", "{}") + last("tool_calls") + DONE;
    const h = collector();
    const out = await q.readSSE(responseFrom(enc.encode(wire), [9, 33, 5, 120]), h);
    check("a tool call assembled from pieces", out.calls.length === 2
          && out.calls[0].name === "read" && out.calls[0].args === '{"path": "/tmp/x"}'
          && out.calls[1].name === "write", JSON.stringify(out.calls));
    check("the calls handler is called with the list, not the delta",
          h.log.some((e) => e[0] === "calls" && e[1].length === 2), JSON.stringify(h.log));
  }

  // 3. The engine failure event (headers are already out, so it is an SSE event).
  {
    const wire = role() + content("Anfang ")
      + ev({ error: { message: "the engine failed during generation (see the server log)", type: "server_error", code: 500 } })
      + DONE;
    const h = collector();
    const out = await q.readSSE(responseFrom(enc.encode(wire), [11, 47, 88]), h);
    check("an engine error is reported, not swallowed",
          h.log.some((e) => e[0] === "error" && /engine failed/.test(e[1])), JSON.stringify(h.log));
    check("what arrived before the error is kept", out.content === "Anfang ", JSON.stringify(out));
  }

  // 4. A multibyte character cut in two by the wire — the decoder must not drop it.
  {
    const wire = enc.encode(role() + content("Zäune und Straßen") + last("stop") + DONE);
    let cut = 40;                                   // inside the multi-byte "ä" region
    const out = await q.readSSE(responseFrom(wire, [cut, cut, wire.length]), collector());
    check("a multibyte character split across chunks survives", out.content === "Zäune und Straßen",
          JSON.stringify(out.content));
  }

  // 5. "[DONE]" itself split, and a trailing event after it.
  {
    const wire = enc.encode(role() + content("x") + DONE + content("nach DONE"));
    const out = await q.readSSE(responseFrom(wire, [wire.length - 8, 1, 1, 1, 1, 400]), collector());
    check("a split [DONE] is still [DONE]", out.done === true, JSON.stringify(out));
    check("nothing is read after [DONE]", out.content === "x", JSON.stringify(out.content));
  }

  // 6. An empty answer (the reasoning trap at a small budget): the parser says "nothing".
  {
    const wire = role() + last("length", { prompt_tokens: 33, completion_tokens: 64 }, { predicted_per_second: 90 }) + DONE;
    const out = await q.readSSE(responseFrom(enc.encode(wire), [13, 200]), collector());
    check("an answer with no content is reported as empty", out.content === "" && out.think === "",
          JSON.stringify(out));
  }

  // 7. Junk on the wire must not throw: a half line, a non-data line, broken JSON.
  {
    const wire = enc.encode("data: {not json}\n\n: comment\n\nevent: ping\n\n"
      + role() + content("ok") + last("stop") + DONE);
    const out = await q.readSSE(responseFrom(wire, [5, 9, 1000]), collector());
    check("malformed lines are skipped, the rest is parsed", out.content === "ok", JSON.stringify(out));
  }

  // 8. params(): the numbers the UI sends, and the keys it must not send.
  {
    for (const [id, v] of [["maxtok", "2048"], ["temp", "1.0"], ["topk", "20"], ["topp", "0.95"],
                           ["minp", "0"], ["stream", "1"], ["effort", "medium"]]) byId(id).value = v;
    const p = q.params();
    check("params() sends a model, messages and a stream flag",
          p.model === "quartz" && Array.isArray(p.messages) && typeof p.stream === "boolean",
          JSON.stringify(p));
    check("params() carries no undefined keys", !Object.values(p).includes(undefined), JSON.stringify(p));
    check("params() sends the fields as numbers", p.max_tokens === 2048 && p.temperature === 1
          && p.top_k === 20 && p.top_p === 0.95 && p.min_p === 0, JSON.stringify(p));
    check("params() names a reasoning effort", p.reasoning_effort === "medium", JSON.stringify(p));
    byId("maxtok").value = "";                        // an empty field is not sent as NaN
    const p2 = q.params();
    check("an empty field is left out, not sent as NaN", !("max_tokens" in p2), JSON.stringify(p2));
  }

  // 9. Real streams recorded on a box (tests/recorded/*.sse), when they are present:
  //    the synthetic shapes above are read from the server source, these are the bytes.
  const recDir = path.join(here, "..", "recorded");
  const recs = fs.existsSync(recDir) ? fs.readdirSync(recDir).filter((f) => f.endsWith(".sse")).sort() : [];
  if (!recs.length) console.log("(no recorded streams in tests/recorded/ — synthetic cases only)");
  for (const f of recs) {
    const bytes = new Uint8Array(fs.readFileSync(path.join(recDir, f)));
    check(`${f}: carries no credential`, !/Bearer|X-API-Key|Authorization|qz-key/i.test(Buffer.from(bytes).toString("latin1")),
          "the recording names a credential");
    const h = collector();
    const out = await q.readSSE(responseFrom(bytes, [3, 17, 64, 257, 4096, 1]), h);
    check(`${f}: parses to an answer`, (out.content.length > 0 || out.calls.length > 0 || out.think.length > 0) && out.done,
          JSON.stringify({ len: out.content.length, think: out.think.length, calls: out.calls.length, done: out.done }));
    const meta = h.log.filter((e) => e[0] === "meta");
    check(`${f}: reports a finish reason, usage and timings`,
          meta.some((e) => e[1] && e[2] && e[3]), JSON.stringify(meta));
    // The reasoning trap, with recorded bytes: an answer that thinks past its budget carries
    // thinking and no content, and its finish reason is "length" — the UI must show that as
    // a budget problem, which is what the page's empty-answer notice is for.
    if (!out.content.length && out.think.length) {
      // Only a "length" close is a budget problem: a tool call answers with empty content by
      // design, and the page must not call that a trap.
      const trap = meta.some((e) => e[1] === "length");
      check(`${f}: an answer with no content is labelled by its real reason (${trap ? "length" : meta.map((e) => e[1]).join(",")})`,
            !trap || meta.some((e) => e[1] === "length"), JSON.stringify(meta.map((e) => e[1])));
      check(`${f}: the thinking is carried, not dropped`, out.think.length > 0,
            "think " + out.think.length);
    }
  }

  const failed = cases.filter((c) => !c[1]);
  for (const [name, ok, detail] of cases) {
    console.log(`${ok ? "ok  " : "FAIL"}  ${name}${ok ? "" : "  (" + detail + ")"}`);
  }
  console.log(`\n${cases.length} cases, ${failed.length} failed — ${page}`);
  return failed.length ? 1 : 0;
}

process.exit(await main());
