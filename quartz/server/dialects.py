"""Per-architecture chat dialects: how a model's generated text splits into
reasoning, content and tool calls, whole or streamed, keyed on the GGUF
general.architecture."""
import json
import re
import uuid


def _call(name, args):
    return {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
            "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}}


def _param_types(tools):
    """JSON schema type per function name and parameter, from the request's tools."""
    types = {}
    for t in tools or []:
        f = t.get("function", t) if isinstance(t, dict) else {}
        props = ((f.get("parameters") or {}).get("properties") or {}) if isinstance(f, dict) else {}
        types[f.get("name")] = {k: (v or {}).get("type") for k, v in props.items() if isinstance(v, dict)}
    return types


class Dialect:
    """The interface. A stream gets the callbacks reasoning(s), content(s) and
    calls(list), each returning bool, where False means the client is gone."""
    special_pieces = False      # decode control tokens into the text (the parser reads them)
    template_tags = ()

    def output_specials(self, think_open, tools):
        """Control pieces to keep for parsing, or a bool for all or none."""
        return self.special_pieces

    def think_open(self, rendered):
        """Whether the rendered prompt leaves the model inside its reasoning."""
        return False

    def answer_open(self, rendered):
        """The rendered prompt with thinking off: the model's turn opened as the answer.
        Templates that skip thinking on their own (enable_thinking) leave it as is."""
        return rendered

    def parse(self, text, think_open, tools, complete=True):
        """Split a whole answer into (reasoning or None, content, tool calls). `complete`
        is whether the model ended on its own: a cut answer keeps a half-written call
        as content."""
        raise NotImplementedError

    def stream(self, think_open, tools, reasoning, content, calls):
        """The streaming parser. feed(s) -> bool, close(complete) -> the tool calls sent."""
        raise NotImplementedError

    def flags(self, text, think_open, content, calls):
        """Trace flags for answers that look cut short or malformed."""
        return []


class Qwen(Dialect):
    """Reasoning sits between the <think> and </think> tags the template opens, and
    tool calls come in XML or JSON <tool_call> blocks."""
    TOOL_OPEN = "<tool_call>"

    def think_open(self, rendered):
        return rendered.rstrip(" ").endswith("<think>\n")

    @staticmethod
    def split_reasoning(text, think_open):
        """With thinking open, the text up to </think> is reasoning, all of it if the
        tag never comes."""
        if not think_open:
            return None, text
        if "</think>" in text:
            r, c = text.split("</think>", 1)
            return r.replace("<think>", "").strip(), c.lstrip("\n")
        return text.replace("<think>", "").strip(), ""

    @classmethod
    def parse_tool_calls(cls, text, tools, complete=True):
        """Split XML or JSON tool calls off the text, giving the content before the first
        call, OpenAI tool_calls and the raw text of a call cut short (empty when none);
        values parse as JSON unless the schema says string."""
        i = text.find(cls.TOOL_OPEN)
        if i < 0:
            return text, [], ""
        content = text[:i].rstrip()
        types = _param_types(tools)
        calls, raw = [], ""
        # </tool_call> closes the element only when the next <tool_call> or the end
        # follows, so values that contain the tag itself (code, docs) survive
        for blk in re.finditer(r"<tool_call>(.*?)(</tool_call>\s*(?=<tool_call>|$)|$)", text[i:], re.S):
            body = blk.group(1)
            is_json = body.strip().startswith("{")
            # a cut answer keeps only the calls the model closed: </function> ends the XML
            # form, </tool_call> the JSON one, which group 2 holds when it ended the block
            if not complete and not (blk.group(2) or ("</tool_call>" if is_json else "</function>") in body):
                raw = text[i + blk.start():]
                break
            name, args = None, {}
            fm = (re.search(r"<function=([^>\n]+)>(.*)</function>\s*$", body, re.S)
                  or re.search(r"<function=([^>\n]+)>(.*?)(?:</function>|$)", body, re.S))
            if fm:
                name = fm.group(1).strip()
                pt = types.get(name, {})
                for pm in re.finditer(r"<parameter=([^>\n]+)>(.*?)</parameter>\s*(?=<parameter=[^>\n]+>|$)",
                                      fm.group(2), re.S):
                    k, v = pm.group(1).strip(), pm.group(2)
                    if v.startswith("\n"):
                        v = v[1:]
                    if v.endswith("\n"):
                        v = v[:-1]
                    if pt.get(k) != "string":
                        try:
                            v = json.loads(v)
                        except ValueError:
                            pass
                    args[k] = v
            elif is_json:
                try:
                    j, _ = json.JSONDecoder().raw_decode(body.strip())   # text after the call is not ours
                    name, args = j.get("name"), j.get("arguments") or {}
                    if isinstance(args, str):
                        args = json.loads(args)
                except ValueError:
                    name = None
            if name:
                calls.append(_call(name, args))
        return content, calls, raw

    def parse(self, text, think_open, tools, complete=True):
        reasoning, content = self.split_reasoning(text, think_open)
        calls = []
        if tools:
            content, calls, raw = self.parse_tool_calls(content, tools, complete)
            if raw:                                  # a call cut short stays text
                content = (content + "\n" + raw) if content else raw
        return reasoning, content, calls

    def stream(self, think_open, tools, reasoning, content, calls):
        return _QwenStream(self, think_open, tools, reasoning, content, calls)

    def flags(self, text, think_open, content, calls):
        f = []
        if think_open and "</think>" not in text:
            f.append("think never closed")
        if not calls and ("<tool_call" in (content or "") or "<function=" in (content or "")):
            f.append("unparsed tool call text")
        return f


class _QwenStream:
    def __init__(self, d, think_open, tools, reasoning, content, calls):
        self.d, self.tools = d, tools
        self.send_r, self.send_c, self.send_calls = reasoning, content, calls
        self.think, self.buf = think_open, ""                # reasoning until </think>
        self.on, self.pend, self.tail = False, "", ""        # tools: content up to <tool_call> is sent, the rest held

    def _content(self, s):
        if not self.tools:
            return self.send_c(s)
        if self.on:
            self.tail += s
            return True
        T = self.d.TOOL_OPEN
        buf = self.pend + s
        i = buf.find(T)
        if i >= 0:
            self.on, self.pend, self.tail = True, "", buf[i:]
            out = buf[:i]
        else:                                    # hold a suffix that may open a call
            k = next((n for n in range(min(len(T) - 1, len(buf)), 0, -1) if T.startswith(buf[-n:])), 0)
            out, self.pend = (buf[:-k], buf[-k:]) if k else (buf, "")
        return self.send_c(out) if out else True

    def feed(self, s):
        if not self.think:
            return self._content(s)
        self.buf += s
        if "</think>" in self.buf:
            r, c = self.buf.split("</think>", 1)
            self.think = False
            ok = True
            r = r.replace("<think>", "")
            if r:
                ok = self.send_r(r)
            c = c.lstrip("\n")
            if c and ok:
                ok = self._content(c)
            return ok
        keep = len("</think>") - 1              # a split closing tag stays buffered
        out, self.buf = self.buf[:-keep] if len(self.buf) > keep else "", \
            self.buf[-keep:] if len(self.buf) > keep else self.buf
        out = out.replace("<think>", "")
        return self.send_r(out) if out else True

    def close(self, complete=True):
        if self.think and self.buf:
            self.send_r(self.buf.replace("<think>", ""))
        if self.tools and self.pend and not self.on:
            self.send_c(self.pend)
        calls = []
        if self.tools and self.on:
            _, calls, raw = self.d.parse_tool_calls(self.tail, self.tools, complete)
            if raw:                              # a call cut short stays text
                self.send_c(raw)
            elif not calls:                      # no parsable call: the text goes out as content
                self.send_c(self.tail)
            if calls:
                self.send_calls(calls)
        return calls


class Qwen4(Qwen):
    template_tags = ("<think>", "</think>", "<tool_call>", "</tool_call>")
    _reason_tags = frozenset((b"<think>", b"</think>"))
    _tool_tags = frozenset((b"<tool_call>", b"</tool_call>"))

    def think_open(self, rendered):
        return rendered.rstrip().endswith("<think>")

    def output_specials(self, think_open, tools):
        tags = self._reason_tags if think_open else frozenset()
        return tags | self._tool_tags if tools else tags


class Inkling(Dialect):
    """Model messages are control-token blocks:
    <|message_model|>[name]<|content_KIND|>body<|end_message|>, with KIND one of
    thinking, text, invoke_tool_json ({"name", "args"}) or invoke_tool_text. The
    answer ends with <|content_model_end_sampling|>."""
    special_pieces = True
    _KIND = {"<|content_thinking|>": "think", "<|content_text|>": "text",
             "<|content_invoke_tool_json|>": "tool_json", "<|content_invoke_tool_text|>": "tool_text"}
    _ENDS = ("<|message_model|>", "<|end_message|>", "<|content_model_end_sampling|>")
    _MARKS = list(_KIND) + list(_ENDS)
    _TOK = re.compile("|".join(re.escape(m) for m in _MARKS))   # other <|..|> text stays text
    _HOLD = max(len(m) for m in _MARKS) - 1

    def answer_open(self, rendered):
        # the template has no generation prompt: the model writes <|message_model|> itself and
        # then picks thinking or text, thinking even at effort 0. Thinking off opens the turn as text.
        if not rendered.endswith("<|message_model|>"):
            rendered += "<|message_model|>"
        return rendered + "<|content_text|>"

    def parse(self, text, think_open, tools, complete=True):
        out = {"r": [], "c": [], "calls": []}
        s = _InklingStream(lambda x: out["r"].append(x) or True, lambda x: out["c"].append(x) or True,
                           lambda x: out["calls"].extend(x) or True, tools)
        s.feed(text)
        s.close(complete)
        r = "".join(out["r"]).strip()
        return (r if out["r"] else None), "".join(out["c"]).strip("\n"), out["calls"]

    def stream(self, think_open, tools, reasoning, content, calls):
        return _InklingStream(reasoning, content, calls, tools)

    def flags(self, text, think_open, content, calls):
        f = []
        if "<|message_model|>" in text and "<|end_message|>" not in text.rsplit("<|message_model|>", 1)[1]:
            f.append("message never closed")
        return f


class _InklingStream:
    def __init__(self, reasoning, content, calls, tools=None):
        self.send_r, self.send_c, self.send_calls = reasoning, content, calls
        self.tools = tools                       # without tools a call's text stays content
        self.mode, self.name, self.body, self.buf = "out", "", "", ""   # out | head | think | text | tool_* | skip
        self.calls = []

    def _text(self, s):
        if not s:
            return True
        if self.mode == "think":
            return self.send_r(s)
        if self.mode in ("text", "out"):
            return self.send_c(s)
        if self.mode == "head":
            self.name += s
        elif self.mode.startswith("tool"):
            self.body += s
        return True

    def _end_tool(self):
        name, body = self.name.strip(), self.body.strip()
        if self.mode == "tool_json":
            try:
                j = json.loads(body)
                self.calls.append(_call(j.get("name") or name, j.get("args") or j.get("arguments") or {}))
                return
            except (ValueError, AttributeError):
                pass
        if name:
            self.calls.append(_call(name, body))

    def _marker(self, m):
        if m == "<|message_model|>":
            if self.mode.startswith("tool"):
                self._end_tool()
            self.mode, self.name, self.body = "head", "", ""
        elif m in Inkling._KIND:
            kind = Inkling._KIND[m]
            self.mode = kind if self.tools or not kind.startswith("tool") else "text"
        elif m == "<|end_message|>":
            if self.mode.startswith("tool"):
                self._end_tool()
            self.mode = "skip"
        elif m == "<|content_model_end_sampling|>":
            self.mode = "skip"

    def feed(self, s):
        self.buf += s
        ok = True
        while ok:
            m = Inkling._TOK.search(self.buf)
            if not m:
                break
            ok = self._text(self.buf[:m.start()])
            self._marker(m.group(0))
            self.buf = self.buf[m.end():]
        # a marker split across deltas stays buffered
        i = self.buf.rfind("<", max(0, len(self.buf) - Inkling._HOLD))
        hold = i >= 0 and any(m.startswith(self.buf[i:]) for m in Inkling._MARKS)
        out, self.buf = (self.buf[:i], self.buf[i:]) if hold else (self.buf, "")
        return self._text(out) and ok

    def close(self, complete=True):
        self._text(self.buf)
        self.buf = ""
        if self.mode.startswith("tool"):
            if complete:                         # the model ended on its own: the call counts
                self._end_tool()
            else:                                # cut mid-call: its body stays text
                self.send_c(self.body)
            self.mode = "skip"
        if self.calls:
            self.send_calls(self.calls)
        return self.calls


class NemoChonk(Dialect):
    """Mistral 5 / NemoChonk dialect: optional [THINK]...[/THINK] reasoning blocks."""
    template_tags = (
        "<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]",
        "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
        "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_CALLS]", "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]", "[TOOL_CONTENT]", "[ARGS]", "[CALL_ID]",
        "[IMG]", "[IMG_BREAK]", "[IMG_END]",
    )
    _reason_tags = frozenset((b"[THINK]", b"[/THINK]"))
    _tool_tags = frozenset((b"[TOOL_CALLS]", b"[ARGS]", b"[CALL_ID]"))

    def think_open(self, rendered):
        return rendered.rstrip().endswith("[THINK]")

    def output_specials(self, think_open, tools):
        return (self._reason_tags | self._tool_tags) if tools else self._reason_tags

    @staticmethod
    def _parse_tool_calls(text):
        if "[TOOL_CALLS]" not in text:
            return text, []
        head, tail = text.split("[TOOL_CALLS]", 1)
        out = []
        for idx, chunk in enumerate(tail.split("[TOOL_CALLS]")):
            chunk = chunk.strip()
            if not chunk or "[ARGS]" not in chunk:
                continue
            name, raw_args = chunk.split("[ARGS]", 1)
            name = name.strip()
            if "[CALL_ID]" in name:
                name = name.split("[CALL_ID]", 1)[0].strip()
            raw_args = raw_args.strip()
            try:
                parsed = json.loads(raw_args)
                args_str = json.dumps(parsed, ensure_ascii=False)
            except Exception:
                args_str = raw_args
            out.append({
                "id": "call_" + uuid.uuid4().hex[:24],
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            })
        return head.rstrip(), out

    def parse(self, text, think_open, tools, complete=True):
        if "[/THINK]" in text:
            r, c = text.split("[/THINK]", 1)
            c, tc = self._parse_tool_calls(c.lstrip("\n")) if tools else (c.lstrip("\n"), [])
            return r.replace("[THINK]", "").strip(), c, tc
        if think_open or text.lstrip().startswith("[THINK]"):
            return text.replace("[THINK]", "").strip(), "", []
        c, tc = self._parse_tool_calls(text) if tools else (text, [])
        return None, c, tc

    def stream(self, think_open, tools, reasoning, content, calls):
        parse_tc = self._parse_tool_calls
        class _Stream:
            def __init__(self):
                self.think = think_open
                self.in_tools = False
                self.buf = ""
                self.tool_buf = ""
                self.started = think_open
                self.lead_nl = False
            def _flush_think(self, s):
                return reasoning(s) if s else True
            def _flush_content(self, s):
                if not s:
                    return True
                if self.lead_nl:
                    s = s.lstrip("\n")
                    if s:
                        self.lead_nl = False
                if not s:
                    return True
                if not tools:
                    return content(s)
                if self.in_tools:
                    self.tool_buf += s
                    return True
                self.buf += s
                idx = self.buf.find("[TOOL_CALLS]")
                if idx >= 0:
                    head = self.buf[:idx]
                    self.tool_buf = self.buf[idx:]
                    self.buf = ""
                    self.in_tools = True
                    return content(head) if head else True
                if len(self.buf) > 11:
                    out = self.buf[:-11]
                    self.buf = self.buf[-11:]
                    return content(out)
                return True
            def feed(self, s):
                if not self.started:
                    self.buf += s
                    t = self.buf.lstrip()
                    if "[THINK]".startswith(t) and len(t) < 7:
                        return True
                    self.started = True
                    if t.startswith("[THINK]"):
                        self.think = True
                        self.buf = t[7:]
                    else:
                        out = self.buf
                        self.buf = ""
                        return self._flush_content(out)
                elif self.think:
                    self.buf += s
                else:
                    return self._flush_content(s)
                if self.think:
                    idx = self.buf.find("[/THINK]")
                    if idx >= 0:
                        r = self.buf[:idx]
                        c = self.buf[idx + 8:]
                        self.think = False
                        self.buf = ""
                        self.lead_nl = True
                        ok = self._flush_think(r)
                        return self._flush_content(c) if ok else False
                    if len(self.buf) > 7:
                        out = self.buf[:-7]
                        self.buf = self.buf[-7:]
                        return self._flush_think(out)
                    return True
                return True
            def close(self, complete=True):
                if self.buf:
                    if self.think:
                        self._flush_think(self.buf.replace("[THINK]", ""))
                    elif not self.in_tools:
                        content(self.buf)
                    self.buf = ""
                if self.tool_buf:
                    head, tc = parse_tc(self.tool_buf)
                    self.tool_buf = ""
                    if head:
                        content(head)
                    if tc:
                        calls(tc)
                    return tc
                return []
        return _Stream()


DIALECTS = {"qwen35": Qwen, "qwen4exp": Qwen4, "inkling2_loop": Inkling, "nemochonk": NemoChonk}


def for_arch(arch):
    if arch not in DIALECTS:
        raise RuntimeError("no chat dialect for architecture '%s' (quartz/server/dialects.py)" % arch)
    return DIALECTS[arch]()
