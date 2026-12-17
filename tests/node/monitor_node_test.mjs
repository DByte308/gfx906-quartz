#!/usr/bin/env node
/* The gate for the monitor view — no browser, no engine, no GPU.

   The monitor is numbers and lines, so its failure modes are a number that is wrong, late,
   invented, or quietly absent, and a chart that reads as noise: a null drawn as 0, two
   metrics in one chart, one box's watchdog marks baked into a contribution, a temperature
   row that buries the one value that matters, a panel that wastes the width. All of that is
   assertable on plain data, so the page's shaping functions are driven here.

   Inputs:
     - tests/recorded/stats-box.json — the real GET /stats answer from a 2x MI50 gfx906 box (2026-12-06);
       it was recorded before the `ctx` field landed, which is why the Context tile has a case
       for a recording that answers no ctx block at all;
     - synthetic answers for what a live box never hands you on demand: cpu fields, a missing
       sensor, a card that vanishes, an empty answer, a request in flight, 401, network gone.

     node tests/node/monitor_node_test.mjs

   Exit 0 = every case passed; exit 1 = at least one failed, with the case named.
*/
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const page = path.join(here, "..", "..", "quartz", "server", "web", "index.html");
const fixture = path.join(here, "..", "recorded", "stats-box.json");

const cases = [];
const check = (name, ok, detail = "") => cases.push([name, ok, detail]);
const html = fs.readFileSync(page, "utf8");

/* ---------------------------------------------------------------- page under test */

function stubNode(tag, opts = {}, ops = []) {
  const kids = [];
  const node = {
    tagName: tag, children: kids, className: "", textContent: "", value: "", title: "",
    disabled: false, style: {}, dataset: {}, files: [], clientWidth: 420, clientHeight: 132,
    append: (...k) => kids.push(...k),
    prepend: (...k) => kids.unshift(...k),
    replaceChildren: (...k) => { kids.length = 0; kids.push(...k); },
    after: () => {}, remove: () => {}, focus: () => {}, scrollIntoView: () => {},
    addEventListener: () => {}, setPointerCapture: () => {},
    // A stub canvas has no 2d context by default: the page must survive that, and the line
    // maths is gated through chartData()/scaleFor()/xTicks(). With opts.canvas the test hands
    // out a RECORDING context, so "the chart is drawn at all, with finite coordinates" is a
    // measured case and not a hope expressed in a browser.
  };
  if (opts.canvas) {
    node.getContext = () => ({
      canvas: node,
      clearRect: (...a) => ops.push(["clearRect", ...a]),
      fillRect: (...a) => ops.push(["fillRect", ...a]),
      beginPath: () => ops.push(["beginPath"]),
      moveTo: (...a) => ops.push(["moveTo", ...a]),
      lineTo: (...a) => ops.push(["lineTo", ...a]),
      arc: (...a) => ops.push(["arc", ...a]),
      stroke: () => ops.push(["stroke"]),
      fill: () => ops.push(["fill"]),
      fillText: (t, x, y) => ops.push(["fillText", String(t), x, y]),
      set font(v) { ops.font = v; }, get font() { return ops.font; },
      set strokeStyle(v) { ops.strokeStyle = v; }, get strokeStyle() { return ops.strokeStyle; },
      set fillStyle(v) { ops.fillStyle = v; }, get fillStyle() { return ops.fillStyle; },
      set lineWidth(v) { ops.lineWidth = v; }, get lineWidth() { return ops.lineWidth; },
    });
  }
  return node;
}

function loadPage(opts = {}) {
  const m = html.match(/<script>([\s\S]*?)<\/script>/);
  if (!m) throw new Error("no <script> block in " + page);

  const nodes = new Map();
  const ops = [];
  const byId = (id) => {
    if (!nodes.has(id)) nodes.set(id, stubNode("div", opts, ops));
    return nodes.get(id);
  };
  const store = new Map();
  const calls = [];
  const doc = {
    getElementById: byId,
    createElement: stubNode,
    createTextNode: (t) => ({ nodeType: 3, textContent: t }),
    addEventListener: (what, fn) => { (doc._listeners ||= {})[what] = fn; },
    hidden: opts.hidden === undefined ? false : opts.hidden,
  };
  // Node has a real setInterval, so a harness that leaves it alone measures nothing about the
  // page's scheduling. Handed out as a spy: the period, the count of live intervals, every
  // clear. "The panel polls 20 times a second" and "the interval outlives the tab" become
  // assertable.
  const timers = { periods: [], cleared: [], live: new Map(), next: 1 };
  const globals = {
    document: doc,
    window: { addEventListener: () => {} },
    devicePixelRatio: 1,
    sessionStorage: {
      getItem: (k) => (store.has(k) ? store.get(k) : null),
      setItem: (k, v) => store.set(k, String(v)),
    },
    crypto: { randomUUID: () => "00000000-0000-0000-0000-000000000000" },
    performance: { now: () => 0 },
    // The monitor polls /stats; the chat page polls /v1/models and /health. Every URL is
    // recorded, so a double-polling panel is a measured case, not a hope.
    fetch: async (url) => {
      calls.push(url);
      if (String(url).includes("/stats")) {
        if (opts.statsThrows) throw new Error(opts.statsThrows);
        if (opts.statsStatus && opts.statsStatus !== 200) {
          return { ok: false, status: opts.statsStatus, json: async () => ({}), text: async () => "" };
        }
        return { ok: true, status: 200, json: async () => (opts.stats || {}) };
      }
      return {
        ok: true, status: 200,
        json: async () => ({ data: [opts.models || { id: "quartz-qwen4-35b-a3b", max_ctx: 262144 }] }),
        text: async () => "",
      };
    },
    setInterval: (fn, ms) => { timers.periods.push(ms); const id = timers.next++; timers.live.set(id, fn); return id; },
    clearInterval: (id) => { timers.cleared.push(id); timers.live.delete(id); },
  };
  const fn = new Function(...Object.keys(globals), m[1] + "\nreturn window.__quartz;");
  const api = fn(...Object.values(globals));
  if (!api || !api.monitor) throw new Error("the page exports no window.__quartz.monitor");
  return { api, byId, calls, doc, timers, ops };
}

/* ------------------------------------------------------------------- the answers */

const BOX = JSON.parse(fs.readFileSync(fixture, "utf8"));

const flat = (over = {}) => ({
  model: { id: "quartz-qwen4-35b-a3b", arch: "qwen4exp", name: "Qwen4-35B-A3B",
           max_ctx: 262144, vision: false, dspine: true },
  run: "arm-a2-qwen4-256k", trace_dir: "/data/logs/arm-a2-qwen4-256k", trace_files: [],
  in_flight: 0, queued: null,
  ctx: { used: 3129, source: "last", streams: [], max_ctx: 262144, pct: 1.19 },
  live: { streams: 0, decoding: 0, decode_tps: 0, per_stream: [], progress_streams: 0,
          prefill_tps: 1721.9, tokens_per_round: 1.87 },
  last: { cache_n: 13, prompt_n: 1081, prompt_ms: 627.8, prompt_per_second: 1721.9,
          predicted_n: 2048, predicted_ms: 20309.2, predicted_per_second: 100.8,
          tokens_per_cycle: 1.87, rid: "chatcmpl-x", stop: "length", when: 1796556614 },
  totals: { requests: 2, prompt_tokens: 1142, gen_tokens: 2748, prefill_s: 1.692,
            decode_s: 27.463, cache_hit_tokens: 13, aborted: 0, errors: 0 },
  gpu: [{ card: "card0", busy_pct: 0, vram_used_mib: 23928, vram_total_mib: 32752,
          temp_c: 33, temp_label: "junction",
          temps: [{ label: "edge", c: 30 }, { label: "junction", c: 33 }, { label: "mem", c: 34 }],
          power_cap_w: 100, power_input_w: 23 },
        { card: "card1", busy_pct: 0, vram_used_mib: 23928, vram_total_mib: 32752,
          temp_c: 34, temp_label: "junction",
          temps: [{ label: "edge", c: 32 }, { label: "junction", c: 34 }],
          power_cap_w: 100, power_input_w: 23 }],
  host: { mem_total_gb: 91.92, mem_available_gb: 67.52, rss_gb: 22.29, locked_gb: 0, pinned_gb: 0 },
  uptime_s: 1103.1, pid: 7, lib: "libquartz.so", key: { set: true },
  ...over,
});

// A shape /stats does not answer today: the cpu block patch 0005 is meant to add.
const withCpu = (pct, load1, cores) => flat({ cpu: { count: cores, load1: load1, load5: null,
                                                    load15: null, pct: pct } });

const line = (data, label) => data.lines.find((l) => l.label === label) || { pts: [] };
const rowText = (box) => box.children[0].children.map((n) => n.className + "|" + n.textContent);

/* ------------------------------------------------------------------- cases */

async function main() {
  const { api: q, byId } = loadPage({ stats: BOX });
  const M = q.monitor;

  check("the page loads under a stub DOM and exports the monitor",
        !!M.tiles && !!M.chartData && !!M.scaleFor);
  check("the poll is 2 s", M.POLL_MS === 2000, "POLL_MS=" + M.POLL_MS);
  check("the chart window is 15 minutes", M.WINDOW_S === 900, "WINDOW_S=" + M.WINDOW_S);

  // 1. Contribution rules the file has to keep: English strings, no machine constant, no asset.
  check("the UI carries no German string (contribution surface)",
        !/Auslastung|Temperatur|Registerkarte|Leerlauf|Senden|Abbrechen|Neuer Chat|führbar|ja<\/option>|Bild /.test(html),
        (html.match(/Auslastung|Temperatur|Registerkarte|Senden|Abbrechen|führbar/g) || []).slice(0, 4).join(","));
  check("no memory target and no watchdog mark is baked in (one box's numbers mislead every box)",
        !/24\.9|Soll|watchdog marks|HEAT|LEDGER|tempClass/.test(html)
        && !/>=\s*8[48]\b/.test(html) && !/>=\s*92\b/.test(html),
        (html.match(/24\.9|Soll|HEAT|LEDGER|tempClass|>=\s*8[48]\b|>=\s*92\b/g) || []).slice(0, 5).join(","));
  check("the panel is full width and the chat column is not (a 240-character line is unreadable)",
        (html.match(/max-width:60rem/g) || []).length === 1
        && /#chatwrap \{ max-width:60rem/.test(html)
        && /#charts \{ display:grid; grid-template-columns:repeat\(auto-fit, minmax\(23rem, 1fr\)\)/.test(html),
        (html.match(/max-width:\S+/g) || []).join(","));
  check("one chart per metric: six canvases, each with its own unit in the title",
        ["cv_busy", "cv_vram", "cv_temp", "cv_rate", "cv_ram", "cv_cpu"]
          .every((id) => html.includes('id="' + id + '"'))
        && /GPU utilisation \(%\)/.test(html) && /GPU VRAM \(GB\)/.test(html)
        && /GPU temperature \(°C\)/.test(html) && /Decode rate \(tok\/s\)/.test(html)
        && /Host RAM \(GB\)/.test(html) && /CPU load \(percent of all cores\)/.test(html),
        "the chart grid changed");
  check("the page is one file with no external asset",
        !/<link|<script[^>]+src=|url\(http/i.test(html), "an external reference appeared");
  check("the page carries no chart library", !/chart\.js|plotly|d3\.|echarts/i.test(html),
        "a charting library appeared");
  check("the page never puts a credential on the wire",
        !/Authorization|Bearer|X-API-Key/i.test(html), "the page names an auth header");
  check("the monitor is asked for at the server's own address (relative /stats)",
        /fetch\("\/stats"\)/.test(html), "no relative /stats fetch");

  // 2. The tiles, on the recorded answer from a real box: what the user is shown, and what is gone.
  {
    const t = Object.fromEntries(M.tiles(BOX).map((x) => [x.k, x.v + "|" + x.sub]));
    check("no 'Arm' tile: an internal name is no information for a neutral user",
          !("Arm" in t) && !("arm" in t) && !Object.keys(t).some((k) => /arm/i.test(k)),
          Object.keys(t).join(","));
    check("in-flight is read from the answer", t["In flight"].startsWith("0|"), t["In flight"]);
    check("the queue depth says 'not exposed', because the server answers it null: no queue accessor on the server",
          /not exposed/.test(t["In flight"]), t["In flight"]);

    // the accessor era: the scheduler answers numbers (a 2x MI50 box, 17.12.:
    // queued 1-2 under load, running up to 8, kv_resident in 64-row page steps)
    const withAcc = flat({ queued: 2,
      ctx: { used: 3129, source: "last", streams: [], max_ctx: 262144, pct: 1.19,
             kv_resident: 12288, kv_pct: 4.69 },
      live: { ...flat().live, running: 1 } });
    const tAcc = Object.fromEntries(M.tiles(withAcc).map((x) => [x.k, x.v + "|" + x.sub]));
    check("a scheduler depth the accessor answers is shown as a number, running beside it",
          /queue 2 · running 1/.test(tAcc["In flight"]), tAcc["In flight"]);
    check("the context tile shows the engine's real KV beside the window's rows",
          /engine KV 12,288 tok \(4.7 %\)/.test(tAcc["Context"]), tAcc["Context"]);
    const tAcc0 = Object.fromEntries(M.tiles(flat({ queued: 0,
      ctx: { used: 0, source: "live", streams: [], max_ctx: 262144, pct: 0,
             kv_resident: 0, kv_pct: 0 },
      live: { ...flat().live, running: 0 } })).map((x) => [x.k, x.v + "|" + x.sub]));
    check("an idle engine shows zero, not the dash: 0 is a number, not a missing answer",
          /queue 0 · running 0/.test(tAcc0["In flight"]) && /engine KV 0 tok/.test(tAcc0["Context"]),
          tAcc0["In flight"] + " | " + tAcc0["Context"]);
    check("an idling engine reads 0 tok/s, not a blank and not an invented rate",
          t["Decode tok/s"].startsWith("0|") && /idle/.test(t["Decode tok/s"]), t["Decode tok/s"]);
    check("prefill and tok/round are labelled as the last request's values",
          /last request/.test(t["Prefill tok/s"]) && /last request/.test(t["tok / round"]),
          t["Prefill tok/s"] + " / " + t["tok / round"]);
    check("the last answer carries rate, rows, stop reason and cached rows",
          /100\.8/.test(t["Last answer"]) && /2,048/.test(t["Last answer"])
            && /length/.test(t["Last answer"]) && /13 cached/.test(t["Last answer"]),
          t["Last answer"]);
    check("the RSS tile names VmRSS as the model's footprint and shows the true 0 counters",
          /22\.3 GB/.test(t["Engine RSS"]) && /VmRSS/.test(t["Engine RSS"])
            && /locked 0 \/ pinned 0/.test(t["Engine RSS"]), t["Engine RSS"]);
    check("the CPU tile names the reason it is empty (patch 0005)",
          /patch 0005/.test(t["CPU"]), t["CPU"]);
    check("uptime, pid and the library file are shown",
          /18 min/.test(t["Engine up"]) && /pid 7/.test(t["Engine up"])
            && /libquartz.so/.test(t["Engine up"]), t["Engine up"]);
    const blob = JSON.stringify(M.tiles(BOX));
    check("no tile invents a value",
          !blob.includes("undefined") && !blob.includes("NaN") && !blob.includes("[object Object]"),
          blob.slice(0, 300));
  }

  // 3. An empty answer: every hole prints "–". A monitor that fills holes is the one to fear.
  {
    const t = M.tiles({});
    check("an empty /stats answers, it does not throw", Array.isArray(t) && t.length >= 8, String(t.length));
    check("every tile of an empty answer is '–', a real 0, or the named reason",
          t.every((x) => x.v.includes("–") || x.v.startsWith("0") || /patch 0005/.test(x.v)),
          JSON.stringify(t.map((x) => [x.k, x.v])));
    check("fmt(null) is '–', not 0", M.fmt(null) === "–" && M.fmt(undefined) === "–" && M.fmt("x") === "–",
          JSON.stringify([M.fmt(null), M.fmt(undefined), M.fmt("x")]));
    check("a real 0 stays a 0", M.fmt(0) === "0", M.fmt(0));
    check("MiB to GB is the ledger's unit (23.928 MiB is 25.1 GB, not 23.4)",
          Math.abs(M.gb(23928) - 25.09) < 0.02, "gb=" + M.gb(23928));
  }

  // 4. The card row: one temperature per card, no sensor list, no threshold colour.
  {
    const p = loadPage({ stats: BOX });
    p.api.monitor.paint(BOX, 1_796_556_614_000);
    const rows = p.byId("moncards").children.map((box) => rowText(box));
    check("one row per card in the answer", rows.length === BOX.gpu.length,
          rows.length + " rows for " + BOX.gpu.length + " cards");
    check("the row shows exactly one temperature: the value the server chose by label",
          rows[0].some((s) => /\|33 °C junction/.test(s)), JSON.stringify(rows[0]));
    check("the row carries no sensor list (edge/mem are in the answer, not in the row)",
          !rows[0].some((s) => /edge|mem/.test(s)), JSON.stringify(rows[0]));
    check("the row is uncoloured: heat is the host watchdog's decision, not a UI mark",
          rows[0].every((s) => !/^(warn|crit|shut)\|/.test(s)), JSON.stringify(rows[0]));
    check("utilisation, VRAM and power against the cap stay in the row",
          rows[1].some((s) => /\|0 % busy/.test(s))
            && rows[1].some((s) => /\|25\.1 \/ 34\.3 GB/.test(s))
            && rows[1].some((s) => s.includes("|" + Math.round(BOX.gpu[1].power_input_w)
              + " W at cap " + Math.round(BOX.gpu[1].power_cap_w) + " W")), JSON.stringify(rows[1]));
    check("the tiles reached the DOM", p.byId("montiles").children.length >= 9,
          String(p.byId("montiles").children.length));
    check("the stamp names model, poll and window",
          /quartz-qwen4/.test(p.byId("monstamp").textContent)
            && /poll 2 s/.test(p.byId("monstamp").textContent)
            && /window 15 min/.test(p.byId("monstamp").textContent),
          p.byId("monstamp").textContent);
    check("an idling engine raises no chat warning", p.byId("monmess").textContent === "",
          p.byId("monmess").textContent);
    // the image control carries the server's verdict, not a rule about a model's name
    check("a server answering vision:false says why on the image control",
          /no image path on this server/.test(p.byId("img").title), p.byId("img").title);
    check("no capability rule is keyed to the model's name (this arch takes pictures through --mmproj)",
          !/qwen4/i.test(p.byId("img").title) && !/has no vision/.test(html),
          p.byId("img").title);
  }

  // 4b. The same page on an answer that says the image path is open: a --mmproj projector
  // attached after the model info was read is the live state the field now reports.
  {
    const withProj = flat({ model: { id: "quartz-qwen4-35b-a3b", arch: "qwen4exp",
                                     name: "Qwen4-35B-A3B", max_ctx: 262144,
                                     vision: true, dspine: true } });
    const p = loadPage({ stats: withProj });
    p.api.monitor.paint(withProj, 1_796_556_614_000);
    check("an attached projector leaves the image control open — no note, no grey",
          p.byId("img").title === "", p.byId("img").title);
    check("the verdict has three honest states: open, closed with a reason, silent",
          M.imageNote(null) === null && M.imageNote({}) === null
          && M.imageNote({ model: { vision: true } }) === ""
          && /the server answers 400/.test(M.imageNote({ model: { vision: false } })),
          "imageNote changed");
  }

  // 5. Chart data: one metric per chart, one line per GPU, nulls as gaps.
  {
    const busy = M.chartData(MON0(M, [BOX]), "busy");
    check("the busy chart has one line per card",
          busy.lines.length === 2 && busy.lines.map((l) => l.label).join(",") === "card0,card1",
          JSON.stringify(busy.lines.map((l) => l.label)));
    check("the busy chart is in percent", busy.unit === "%" && line(busy, "card0").pts[0][1] === 0,
          JSON.stringify(busy.lines[0]));

    const vram = M.chartData(MON0(M, [BOX]), "vram");
    check("the vram chart is in GB and reads the real fill",
          vram.unit === "GB" && Math.abs(line(vram, "card0").pts[0][1] - 25.09) < 0.02,
          JSON.stringify(vram.lines.map((l) => l.pts)));
    check("the capacity of each card is named, not drawn as a machine target",
          /capacity: card0 34\.3 GB · card1 34\.3 GB/.test(vram.note), vram.note);

    const temp = M.chartData(MON0(M, [BOX]), "temp");
    check("the temperature chart carries one value per card",
          temp.lines.length === 2 && temp.lines.every((l) => l.pts.length === 1)
            && temp.unit === "°C", JSON.stringify(temp.lines));
    check("the chart says which sensor the value is", /junction/.test(temp.note), temp.note);

    const hot = flat({ gpu: [{ card: "card0", busy_pct: 100, vram_used_mib: 32000, vram_total_mib: 32752,
                               temp_c: 89.4, temp_label: "junction", temps: [], power_cap_w: 100, power_input_w: 158 }] });
    const hotTemp = M.chartData(MON0(M, [BOX, hot]), "temp");
    check("a hot card is drawn as a number, not coloured by a mark in the page",
          line(hotTemp, "card0").pts.some((p) => Math.abs(p[1] - 89.4) < 0.01), JSON.stringify(hotTemp.lines));

    // a null value is a gap, not a 0
    const nulled = flat({ gpu: [{ card: "card0", busy_pct: null, vram_used_mib: null, vram_total_mib: 32752,
                                  temp_c: null, temp_label: null, temps: [], power_cap_w: null, power_input_w: null },
                                BOX.gpu[1]] });
    const nd = M.chartData(MON0(M, [BOX, nulled]), "busy");
    check("a null sensor leaves a gap, never a drawn 0",
          line(nd, "card0").pts.length === 1 && line(nd, "card1").pts.length === 2,
          JSON.stringify(nd.lines.map((l) => [l.label, l.pts.length])));
    check("a card that vanishes from the answer keeps its line (union of names)",
          nd.lines.map((l) => l.label).join(",") === "card0,card1",
          JSON.stringify(nd.lines.map((l) => l.label)));

    const rate = M.chartData(MON0(M, [BOX,
      flat({ in_flight: 1, live: { ...flat().live, decode_tps: 100.5, streams: 1, decoding: 1 } })]), "rate");
    check("the rate chart is one summed line in tok/s",
          rate.lines.length === 1 && rate.unit === "tok/s" && line(rate, "decode (summed over streams)").pts.length === 2,
          JSON.stringify(rate.lines));
    check("a sample that carried chat traffic is marked, and the rule is named",
          rate.traffic.length === 1 && /not leadable/.test(rate.note), JSON.stringify(rate));

    const ram = M.chartData(MON0(M, [BOX]), "ram");
    check("the RAM chart has the two host lines",
          ram.lines.map((l) => l.label).join(" / ") === "mem available / engine RSS (VmRSS)"
            && line(ram, "mem available").pts[0][1] === 67.52, JSON.stringify(ram.lines));
    check("the RAM chart says why the lock counters are not drawn",
          /VmLck \/ VmPin/.test(ram.note), ram.note);
  }

  // 6. The CPU chart: empty with a reason today, two honest lines once patch 0005 lands.
  {
    const empty = M.chartData(MON0(M, [BOX]), "cpu");
    check("no cpu block, no invented line: the chart is empty and says what is missing",
          empty.lines.length === 0 && /patch 0005/.test(empty.note), JSON.stringify(empty));

    const first = M.chartData(MON0(M, [withCpu(null, 12, 16)]), "cpu");
    check("with the block there, a null share is named as the delta's first poll, not as a gap",
          line(first, "load1 per core").pts.length === 1 && !line(first, "cpu busy").pts.length
            && /first poll/.test(first.note) && !/patch 0005/.test(first.note),
          JSON.stringify(first));
    const bare = M.chartData(MON0(M, [withCpu(null, null, 16)]), "cpu");
    check("a cpu block with nothing in it draws no line and says why",
          bare.lines.length === 0 && /first poll/.test(bare.note), JSON.stringify(bare));

    const s5 = M.chartData(MON0(M, [withCpu(37.5, 12, 16)]), "cpu");
    check("with cpu_pct the busy line appears",
          line(s5, "cpu busy").pts.length === 1 && line(s5, "cpu busy").pts[0][1] === 37.5,
          JSON.stringify(s5.lines));
    check("load1 is shown as a percentage of the core count (12 of 16 cores is 75 %)",
          line(s5, "load1 per core").pts[0][1] === 75 && /percentage of the core count/.test(s5.note),
          JSON.stringify(s5));
    const noCores = M.chartData(MON0(M, [withCpu(10, 12, null)]), "cpu");
    check("a load without a core count is not drawn as a percentage",
          line(noCores, "load1 per core").pts.length === 0, JSON.stringify(noCores.lines));

    const t5 = Object.fromEntries(M.tiles(withCpu(37.5, 12, 16)).map((x) => [x.k, x.v + "|" + x.sub]));
    check("the CPU tile reads the cpu block once it exists",
          /38 %|37\.5/.test(t5["CPU"]) && /cores 16/.test(t5["CPU"]), t5["CPU"]);
    const t5b = Object.fromEntries(M.tiles(withCpu(null, 12, 16)).map((x) => [x.k, x.v + "|" + x.sub]));
    check("a null share prints the reason, not 0 %",
          /second poll/.test(t5b["CPU"]), t5b["CPU"]);
  }

  // 7. The axis maths (the chart's readability), and the 15-minute window.
  {
    const flat0 = M.scaleFor([{ label: "a", pts: [[0, 0], [1, 0]] }]);
    check("a flat zero series gets a usable axis (no divide by zero)",
          flat0.min === 0 && flat0.max === 1 && flat0.step > 0, JSON.stringify(flat0));
    const flatN = M.scaleFor([{ label: "a", pts: [[0, 25.1], [1, 25.1]] }]);
    check("a flat non-zero series keeps its value inside the axis",
          flatN.min < 25.1 && flatN.max > 25.1, JSON.stringify(flatN));
    const wide = M.scaleFor([{ label: "a", pts: [[0, 0], [1, 100.5]] }]);
    check("the axis covers the data and the gridlines are sane",
          wide.min <= 0 && wide.max >= 100.5 && wide.step > 0 && (wide.max - wide.min) / wide.step <= 8,
          JSON.stringify(wide));
    check("an empty chart does not throw on the axis",
          M.scaleFor([]).max > 0, JSON.stringify(M.scaleFor([])));
    const t1 = 1_000_000_000;
    const xt = M.xTicks(t1);
    check("four time ticks, in order, ending now, spanning the window",
          xt.length === 4 && xt[3] === t1 && xt[0] === t1 - M.WINDOW_S * 1000
            && xt.every((v, i) => i === 0 || v > xt[i - 1]), JSON.stringify(xt));
    check("the clock label is a clock, not an epoch", /^\d\d:\d\d$/.test(M.clock(t1)), M.clock(t1));

    const s = [];
    M.pushSample(s, flat({ live: { ...flat().live, decode_tps: 100.5 } }), 1_000_000);
    check("a poll lands as one sample", s.length === 1 && s[0].rate === 100.5, JSON.stringify(s));
    M.pushSample(s, {}, 1_000_000 + 2000);
    check("an answer with no live block still samples (the panel has to stay honest)",
          s.length === 2 && s[1].rate === null, JSON.stringify(s[1]));
    M.pushSample(s, flat({ live: { ...flat().live, decode_tps: 90 } }), 1_000_000 + 4000);
    M.pushSample(s, flat({ live: { ...flat().live, decode_tps: 80 } }), 1_000_000 + M.WINDOW_S * 1000 + 4000);
    check("the window keeps 15 minutes and drops what is older",
          s.length === 2 && s[0].rate === 90, JSON.stringify(s.map((x) => x.rate)));
  }

  // 8. The chart notes in the DOM, and the chat-traffic call-out (the measurement rule).
  {
    const busy = flat({ in_flight: 2, live: { ...flat().live, decode_tps: 100.5, streams: 2, decoding: 2 } });
    const p = loadPage({ stats: busy });
    p.api.monitor.paint(busy, 1_796_556_614_000);
    check("chat traffic is called out, in words a user reads",
          /chat traffic running \(2\)/.test(p.byId("monmess").textContent)
            && /not leadable/.test(p.byId("monmess").textContent),
          p.byId("monmess").textContent);
    check("the CPU chart's note reaches the DOM (an empty panel explains itself)",
          /patch 0005/.test(p.byId("cs_cpu").textContent), p.byId("cs_cpu").textContent);
    check("the VRAM chart's capacity note reaches the DOM",
          /capacity/.test(p.byId("cs_vram").textContent), p.byId("cs_vram").textContent);
    check("the rate chart's rule reaches the DOM",
          /chat traffic/.test(p.byId("cs_rate").textContent), p.byId("cs_rate").textContent);
  }

  // 9. The poll: period, pause, resume, and an honest answer when the server is not there.
  {
    const p = loadPage({ stats: BOX });
    const m = p.api.monitor;
    check("the monitor is on from load (the point of the page is to see the box)",
          m.MON.on === true, "on=" + m.MON.on);
    check("exactly one poll interval is live", p.timers.live.size === 1, "live=" + p.timers.live.size);
    check("the interval is scheduled at 2 s",
          p.timers.periods.length === 1 && p.timers.periods[0] === 2000, JSON.stringify(p.timers.periods));
    check("load asks /stats once, not twice", p.calls.filter((u) => u === "/stats").length === 1,
          JSON.stringify(p.calls));

    const before = p.calls.filter((u) => u === "/stats").length;
    m.setMonitor(false);
    check("off clears the interval (no poll left running behind a closed panel)",
          p.timers.live.size === 0 && p.timers.cleared.length === 1, JSON.stringify(p.timers));
    const r = await m.pollMonitor();
    check("the poll respects 'monitor off' and asks nothing",
          r.skip === "off" && p.calls.filter((u) => u === "/stats").length === before,
          JSON.stringify(r) + " " + JSON.stringify(p.calls.slice(before)));
    check("off is visible on the panel", p.byId("mon").className === "off"
          && p.byId("monbtn").textContent === "off",
          p.byId("mon").className + "/" + p.byId("monbtn").textContent);
    m.setMonitor(true);
    check("on schedules exactly one interval again (no pile of intervals per click)",
          p.timers.live.size === 1, "live=" + p.timers.live.size);

    const vis = p.doc._listeners && p.doc._listeners.visibilitychange;
    check("the page registers a visibilitychange listener", typeof vis === "function",
          JSON.stringify(Object.keys(p.doc._listeners || {})));
    p.doc.hidden = true;
    vis();
    check("a hidden tab stops polling", p.timers.live.size === 0, "live=" + p.timers.live.size);
    const afterHide = p.calls.filter((u) => u === "/stats").length;
    await p.api.monitor.pollMonitor();
    check("a hidden tab asks nothing even if called", p.timers.live.size === 0
          && p.calls.filter((u) => u === "/stats").length === afterHide,
          JSON.stringify(p.calls.slice(afterHide)));
    p.doc.hidden = false;
    vis();
    check("a visible tab resumes the poll", p.timers.live.size === 1, "live=" + p.timers.live.size);

    const bad = loadPage({ stats: BOX, statsStatus: 401 });
    const rb = await bad.api.monitor.pollMonitor();
    check("a 401 is reported, not swallowed", rb.ok === false && /401/.test(rb.err), JSON.stringify(rb));
    check("a failed poll marks the stamp and keeps the panel non-empty",
          /401/.test(bad.byId("monstamp").textContent) && bad.byId("monstamp").className === "crit",
          bad.byId("monstamp").textContent);
    const boom = loadPage({ stats: BOX, statsThrows: "network down" });
    const rx = await boom.api.monitor.pollMonitor();
    check("a dead server is a message, not an exception", rx.ok === false && /network down/.test(rx.err),
          JSON.stringify(rx));
  }

  // 10. The recording itself: the answer that reaches a browser must carry no secret.
  {
    const raw = fs.readFileSync(fixture, "utf8");
    check("the recorded /stats answer names no credential",
          !/Bearer|X-API-Key|Authorization|qz-key|api_key/i.test(raw), "the recording names a credential");
    check("the answer reports the key's presence only",
          BOX.key && typeof BOX.key.set === "boolean" && Object.keys(BOX.key).length === 1,
          JSON.stringify(BOX.key));
  }

  // 11. The drawing itself, on a recording 2d context: a chart that computes fine and draws
  //     nothing (or draws NaN off-canvas) is exactly the complaint the panel came back with.
  {
    const busy = flat({ in_flight: 1, live: { ...flat().live, decode_tps: 100.5, streams: 1, decoding: 1 },
                        gpu: [{ card: "card0", busy_pct: 99, vram_used_mib: 25000, vram_total_mib: 32752,
                                 temp_c: 61, temp_label: "junction", temps: [], power_cap_w: 100, power_input_w: 98 },
                               { card: "card1", busy_pct: 97, vram_used_mib: 25000, vram_total_mib: 32752,
                                 temp_c: 63, temp_label: "junction", temps: [], power_cap_w: 100, power_input_w: 96 }] });
    const p = loadPage({ stats: busy, canvas: true });
    p.api.monitor.paint(busy, 1_000_000_000);
    p.api.monitor.paint(flat({ live: { ...flat().live, decode_tps: 88 },
                               gpu: busy.gpu.map((g) => ({ ...g, busy_pct: 40, temp_c: g.temp_c + 2 })) }),
                        1_000_000_000 + 4000);
    const draws = p.ops.filter((o) => o[0] === "stroke").length;
    const lines = p.ops.filter((o) => o[0] === "lineTo");
    const texts = p.ops.filter((o) => o[0] === "fillText");
    check("the charts are drawn (strokes issued)", draws >= 6, "strokes=" + draws);
    check("every line coordinate is finite (a NaN line is an invisible chart)",
          lines.length > 10 && lines.every((o) => isFinite(o[1]) && isFinite(o[2])),
          lines.length + " line segments, first " + JSON.stringify(lines[0]));
    check("the y-axis is labelled with numbers on the canvas",
          texts.filter((o) => /^\d/.test(o[1]) && isFinite(o[2])).length >= 6,
          JSON.stringify(texts.slice(0, 6).map((o) => o[1])));
    check("the x-axis is labelled with times",
          texts.filter((o) => /^\d\d:\d\d$/.test(o[1])).length >= 8,
          JSON.stringify(texts.filter((o) => /:\d\d/.test(o[1])).map((o) => o[1]).slice(0, 8)));
    check("the gridlines stay inside the canvas (width used, not a 320 px strip)",
          lines.every((o) => o[1] >= 0 && o[1] <= 420 && o[2] >= 0 && o[2] <= 132),
          "out of canvas: " + JSON.stringify(lines.filter((o) => o[1] > 420 || o[2] > 132).slice(0, 3)));
    check("a legend is drawn per chart", texts.filter((o) => /card0/.test(o[1])).length >= 3,
          JSON.stringify(texts.filter((o) => /card0/.test(o[1])).map((o) => o[1])));
    const trafficDots = p.ops.filter((o) => o[0] === "arc").length;
    check("the chat-traffic samples are marked with dots", trafficDots >= 2, "arcs=" + trafficDots);

    const p2 = loadPage({ stats: BOX, canvas: true });
    p2.api.monitor.paint(BOX, 1_000_000_000);
    const cpuTexts = p2.ops.filter((o) => o[0] === "fillText" && /patch 0005/.test(o[1]));
    check("the empty CPU chart draws its reason on the canvas, not a zero line",
          cpuTexts.length >= 1 && p2.ops.filter((o) => o[0] === "lineTo").every((o) => isFinite(o[1])),
          JSON.stringify(cpuTexts.map((o) => o[1])));
  }

  // 12. The context window's fill: the monitor's tile (the engine over all its streams), the
  //     chat header (this tab's own conversation), and the holes named instead of filled.
  {
    const tile = (s) => Object.fromEntries(M.tiles(s).map((x) => [x.k, x.v + "|" + x.sub]));
    const tBox = tile(BOX);
    check("the recording answers no ctx block: the tile prints '–' and invents no fill",
          tBox["Context"].startsWith("–|"), tBox["Context"]);

    const tLast = tile(flat());
    check("nothing in flight: the tile shows the last request's window and names it as that",
          tLast["Context"].startsWith("3,129 tok|") && /1\.2 % of ctx 262,144/.test(tLast["Context"])
            && /last request's window/.test(tLast["Context"]), tLast["Context"]);

    const tLive = tile(flat({ ctx: { used: 6144, source: "live", max_ctx: 262144, pct: 2.34,
                                     streams: [{ prompt_n: 4096, gen_n: 0, tokens: 4096 },
                                               { prompt_n: 1024, gen_n: 24, tokens: 1048 }] } }));
    check("a running window is named live and counts the streams behind it",
          tLive["Context"].startsWith("6,144 tok|") && /2\.3 %/.test(tLive["Context"])
            && /2 stream\(s\) in flight/.test(tLive["Context"]), tLive["Context"]);

    const tNo = tile(flat({ ctx: { used: 3129, source: "last", streams: [], max_ctx: null, pct: null } }));
    check("no ceiling in the answer: the rows stay, the share is named missing, not 0 %",
          tNo["Context"].startsWith("3,129 tok|") && /no ctx ceiling/.test(tNo["Context"]),
          tNo["Context"]);
    check("no ctx block at all in an empty answer: the tile is '–', its sub names 'no request yet'",
          /no request yet/.test(tile({})["Context"]), tile({})["Context"]);
  }

  // 13. The chat header: this tab's window, from the usage of its own answer — not the engine's
  //     number, which counts every stream and every client.
  {
    const p = loadPage({ stats: flat() });
    await new Promise((r) => setImmediate(r));      // the banner's answer names the ceiling
    const meta = { replaceChildren: () => {}, append: () => {} };
    p.api.front.renderMeta(meta, "stop", { prompt_tokens: 1081, completion_tokens: 2048 },
                            null, null, 1);
    check("the header carries this tab's window: rows, ceiling, share",
          p.byId("ctx").textContent === "ctx 3,129 / 262,144 · 1.2 %",
          p.byId("ctx").textContent);
    const before = p.byId("ctx").textContent;
    p.api.front.renderMeta(meta, "stop", null, null, null, 1);
    check("an answer with no usage leaves the header alone: no estimated fill",
          p.byId("ctx").textContent === before, p.byId("ctx").textContent);

    const q = loadPage({ stats: flat(), models: { id: "quartz-no-ctx" } });
    await new Promise((r) => setImmediate(r));
    q.api.front.renderMeta(meta, "stop", { prompt_tokens: 1081, completion_tokens: 2048 },
                            null, null, 1);
    check("a model that names no ctx: the rows stay, no percent is computed",
          q.byId("ctx").textContent === "ctx 3,129", q.byId("ctx").textContent);
    check("the header names its own source, so the two numbers are not read as one",
          /id="ctx" title="[^"]*usage[^"]*monitor/.test(html), "the header names no source");
  }

  const failed = cases.filter((c) => !c[1]);
  for (const [name, ok, detail] of cases) {
    console.log(`${ok ? "ok  " : "FAIL"}  ${name}${ok ? "" : "  (" + detail + ")"}`);
  }
  console.log(`\n${cases.length} cases, ${failed.length} failed — ${page}`);
  return failed.length ? 1 : 0;
}

// chartData() reads a samples array in the page's own shape; build it with the page's sampler
// so the test drives the same code path the browser takes.
function MON0(M, answers) {
  const samples = [];
  let t = 1_000_000_000;
  for (const a of answers) { M.pushSample(samples, a, t); t += 2000; }
  return samples;
}

process.exit(await main());
