"""Per-architecture chat dialects: how a model's generated text splits into
reasoning, content and tool calls, whole or streamed, keyed on the GGUF
general.architecture."""
import json
import re
import sys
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


MARK = "\ufdd0"


class Dialect:
    """The interface. A stream gets the callbacks reasoning(s), content(s) and
    calls(list), each returning bool, where False means the client is gone."""
    special_pieces = False      # decode control tokens into the text (the parser reads them)
    template_tags = ()
    control = ()                # the control tokens the parser acts on
    image_end = None            # the control token after an image's rows
    # what stands before a structured answer: thinking opens, thinking closes, a tool call
    schema_tags = (None, None, None)
    schema_message = (None, None)    # message header, text kind (Inkling)
    schema_may_think = False

    # The server puts this noncharacter before the text of each token in `control`. The
    # same words written out in an answer, as when the model quotes a prompt, stay text.
    mark = MARK
    budget_mark = MARK

    def output_specials(self, think_open, tools):
        """Control pieces to keep for parsing, or a bool for all or none."""
        return self.special_pieces

    def left_thinking(self, text, think_open, complete=True):
        """The control token to add when the model ended its turn inside its thinking,
        so that an answer can still come. None when the turn is whole."""
        return None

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
    tool calls come in XML or JSON <tool_call> blocks.

    Qwen quotes its own tags with the real tokens, so the mark alone does not tell a
    quoted tag from a used one: see quoted_close and _OPEN."""
    control = ("<think>", "</think>", "<tool_call>", "</tool_call>")
    schema_tags = control[:3]
    _tags = frozenset(t.encode() for t in control)
    THINK, THINK_END, CALL, CALL_END = (MARK + t for t in control)
    # A second internal mark distinguishes a server-inserted closing tag
    # from a model quoting the real token after an opening backtick.
    budget_mark = MARK + MARK
    BUDGET_END = budget_mark + "</think>"
    _OPEN = re.compile(CALL + r"\s*(?:<function=|\{)")      # a mention is not followed by a call
    _BLOCK = re.compile(CALL + "(.*?)(" + CALL_END + r"\s*(?=" + CALL + "|$)|$)", re.S)
    _QUOTE_END = re.compile(CALL_END + r"\s*`")

    # Qwen3.8's tokenizer has the tags as user-defined tokens, Qwen4's as control tokens.
    template_tags = (*control, "<tool_response>", "</tool_response>")

    def output_specials(self, think_open, tools):
        return self._tags

    def think_open(self, rendered):
        return rendered.rstrip(" ").endswith("<think>\n")

    @staticmethod
    def quoted_close(before):
        """Whether a </think> after this reasoning is quoted: its line has just opened
        inline code, as in: the server waits for `</think>` and then ..."""
        line = before.rstrip().rsplit("\n", 1)[-1]
        return line.endswith("`") and re.sub("```+", "", line).count("`") % 2 == 1

    @classmethod
    def find_close(cls, text):
        """Index of the </think> that ends the reasoning, or -1, and of the last quoted one, or -1."""
        i, quoted = text.find(cls.THINK_END), -1
        while i >= 0 and cls.quoted_close(text[:i]):
            quoted, i = i, text.find(cls.THINK_END, i + 1)
        return i, quoted

    def left_thinking(self, text, think_open, complete=True):
        if not think_open:
            return None
        close, quoted = self.find_close(text)
        # words after a quoted tag can be the answer when the turn ended on its own
        if close >= 0 or (complete and quoted >= 0 and text[quoted + len(self.THINK_END):].strip()):
            return None
        return "</think>"

    @staticmethod
    def in_code(before):
        """Whether the text ends inside a code fence or right after a backtick."""
        return before.endswith("`") or len(re.findall(r"(?m)^\s*```", before)) % 2 == 1

    @classmethod
    def parse_tool_calls(cls, text, tools, complete=True):
        """Parse text that starts with a tool call, giving OpenAI tool_calls and the raw
        text of the calls that were cut short or cannot be read (empty when none); values
        parse as JSON unless the schema says string."""
        types = _param_types(tools)
        calls, raw = [], ""
        # </tool_call> closes the element only when the next <tool_call> or the end
        # follows, so values that contain the tag itself (code, docs) survive
        for blk in cls._BLOCK.finditer(text):
            body = blk.group(1)
            is_json = body.strip().startswith("{")
            # a cut answer keeps only the calls the model closed: </function> ends the XML
            # form, </tool_call> the JSON one, which group 2 holds when it ended the block
            if not complete and not (blk.group(2) or (cls.CALL_END if is_json else "</function>") in body):
                raw += text[blk.start():]
                break
            name, args = None, {}
            fm = (re.search(r"<function=([^>\n]+)>(.*)</function>\s*$", body, re.S)
                  or re.search(r"<function=([^>\n]+)>(.*?)(?:</function>|$)", body, re.S))
            if fm:
                name = fm.group(1).strip()
                pt = types.get(name, {})
                for pm in re.finditer(r"<parameter=([^>\n]+)>(.*?)</parameter>\s*(?=<parameter=[^>\n]+>|$)",
                                      fm.group(2), re.S):
                    k, v = pm.group(1).strip(), pm.group(2).replace(MARK, "")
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
                    # text after the call is not ours
                    j, _ = json.JSONDecoder().raw_decode(body.strip().replace(MARK, ""))
                    name, args = j.get("name"), j.get("arguments") or {}
                    if isinstance(args, str):
                        args = json.loads(args)
                except ValueError:
                    name = None
            if name:
                calls.append(_call(name, args))
            else:
                raw += blk.group(0)
        return calls, raw

    def parse(self, text, think_open, tools, complete=True):
        reasoning, content = [], []
        s = self.stream(think_open, tools, lambda x: reasoning.append(x) or True,
                        lambda x: content.append(x) or True, lambda _: True)
        s.feed(text)
        calls = s.close(complete)
        content = "".join(content)
        return "".join(reasoning).strip() if think_open else None, content.rstrip() if calls else content, calls

    def stream(self, think_open, tools, reasoning, content, calls):
        return _QwenStream(self, think_open, tools, reasoning, content, calls)

    def flags(self, text, think_open, content, calls):
        f = []
        if think_open and self.find_close(text)[0] < 0:
            f.append("think never closed")
        if not calls and ("<tool_call" in (content or "") or "<function=" in (content or "")):
            f.append("unparsed tool call text")
        return f


def _held(buf, tags):
    """Length of the longest end of buf that can start one of the tags."""
    return max((n for t in tags for n in range(1, len(t)) if buf.endswith(t[:n])), default=0)


class _QwenStream:
    def __init__(self, d, think_open, tools, reasoning, content, calls):
        self.d, self.tools = d, tools
        self.send_r, self.send_c = (lambda s, f=f: f(s.replace(MARK, "")) for f in (reasoning, content))
        self.send_calls = calls
        self.think, self.buf = think_open, ""   # reasoning until </think>
        self.sent = ""                          # what went out of the current part, reasoning or content
        self.quoted = -1                        # where in the reasoning the text after a quoted </think> starts
        self.lead = False                       # drop the newlines between </think> and the answer
        self.scan = 0                           # a call is held in buf: where to look for its end

    def _out(self, n):
        out, self.buf = self.buf[:n], self.buf[n:]
        self.sent += out
        return (self.send_r if self.think else self.send_c)(out) if out else True

    def _reason(self):
        """Send the reasoning in buf. True when it ended and the rest of buf is the answer."""
        d = self.d
        if not self.sent and self.buf.startswith(d.THINK):
            self.buf = self.buf[len(d.THINK):]
        while True:
            i = self.buf.find(d.THINK_END)
            if i < 0:
                self.ok = self._out(len(self.buf) - _held(self.buf, (d.THINK, d.THINK_END, d.BUDGET_END)))
                return False
            forced = i > 0 and self.buf.startswith(d.BUDGET_END, i - 1)
            self.ok = self._out(i - 1 if forced else i)
            if forced or not d.quoted_close(self.sent):
                self.buf = self.buf[len(d.BUDGET_END if forced else d.THINK_END):]
                self.think, self.sent, self.lead = False, "", True
                return True
            self.ok = self._out(len(d.THINK_END))
            self.quoted = len(self.sent)

    def feed(self, s):
        d = self.d
        self.buf += s
        self.ok = True
        if self.think and not self._reason():
            return self.ok
        if self.lead:
            self.buf = self.buf.lstrip("\n")
            if not self.buf:
                return self.ok
            self.lead = False
        while self.ok and self.buf:
            if not self.tools:
                return self._out(len(self.buf))
            i = self.buf.find(d.CALL)
            if i < 0:
                return self._out(len(self.buf) - _held(self.buf, (d.CALL,)))
            if i:
                self.ok = self._out(i)
                continue
            if not d._OPEN.match(self.buf):
                rest = self.buf[len(d.CALL):].lstrip()
                if "<function=".startswith(rest):    # too short to tell
                    return True
                self.ok = self._out(len(d.CALL))     # a mention of the tag
                continue
            # A call ends the answer, so the rest is held. One quoted as code goes on as text.
            m = d.in_code(self.sent) and d._QUOTE_END.search(self.buf, self.scan)
            if not m:
                self.scan = max(0, self.buf.rfind(d.CALL_END))
                return True
            self.scan = 0
            self.ok = self._out(m.end())
        return self.ok

    def close(self, complete=True):
        if self.think:
            tail = self.sent[self.quoted:] + self.buf if self.quoted >= 0 and complete else ""
            self._out(len(self.buf))
            if not tail.strip():
                return []
            # The model never ended its reasoning after a tag taken as quoted: that tag
            # was the end, and what followed it is the answer.
            self.think, self.sent, self.lead = False, "", True
            self.feed(tail)
        calls, raw = [], self.buf
        if self.tools and self.d._OPEN.match(self.buf):
            calls, raw = self.d.parse_tool_calls(self.buf, self.tools, complete)
        self.buf = ""
        if raw:                                  # a call cut short or unreadable stays text
            self.send_c(raw)
        if calls:
            self.send_calls(calls)
        return calls


class Qwen4(Qwen):
    def think_open(self, rendered):
        return rendered.rstrip().endswith("<think>")


class Inkling(Dialect):
    """Model messages are control-token blocks:
    <|message_model|>[name]<|content_KIND|>body<|end_message|>, with KIND one of
    thinking, text, invoke_tool_json ({"name", "args"}) or invoke_tool_text. The
    answer ends with <|content_model_end_sampling|>."""
    special_pieces = True
    _KIND = {"<|content_thinking|>": "think", "<|content_text|>": "text",
             "<|content_invoke_tool_json|>": "tool_json", "<|content_invoke_tool_text|>": "tool_text"}
    control = (*_KIND, "<|message_model|>", "<|end_message|>", "<|content_model_end_sampling|>")
    schema_tags = ("<|content_thinking|>", "<|end_message|>", "<|content_invoke_tool_json|>")
    schema_message = ("<|message_model|>", "<|content_text|>")
    schema_may_think = True
    _MARKS = [MARK + t for t in control]
    _TOK = re.compile(MARK + "(" + "|".join(map(re.escape, control)) + ")")   # other <|..|> text stays text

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
                # Not readable: one JSON string of the raw text, which the client must
                # refuse. Some clients complete broken JSON and run what they get.
                body = json.dumps(body, ensure_ascii=False)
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
            self._marker(m.group(1))
            self.buf = self.buf[m.end():]
        # a marker split across deltas stays buffered
        n = len(self.buf) - _held(self.buf, Inkling._MARKS)
        out, self.buf = self.buf[:n], self.buf[n:]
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


class Mistral(Dialect):
    """NemoChonk's tokenizer v15 template. The model opens its own thinking."""
    template_tags = ("<s>", "</s>", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
                     "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
                     "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]",
                     "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[IMG]", "[IMG_BREAK]", "[IMG_END]")
    image_end = "[IMG_END]"
    _reason_tags = frozenset((b"[THINK]", b"[/THINK]"))
    _tool_tags = frozenset((b"[TOOL_CALLS]", b"[ARGS]"))
    control = ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]")
    schema_may_think = True
    schema_tags = ("[THINK]", "[/THINK]", "[TOOL_CALLS]")
    _call_prefix = re.compile(MARK + r"\[TOOL_CALLS\]\s*([^\[\]\s]+?)\s*" + MARK + r"\[ARGS\]\s*")

    def output_specials(self, think_open, tools):
        return self._reason_tags | self._tool_tags if tools else self._reason_tags

    def left_thinking(self, text, think_open, complete=True):
        opened, closed = (text.rfind(self.mark + tag) for tag in ("[THINK]", "[/THINK]"))
        return "[/THINK]" if opened > closed else None

    @staticmethod
    def normalize(messages):
        """Preserve text and thinking blocks, and count roles as v15 does."""
        def blocks(value):
            if isinstance(value, str):
                return [{"type": "text", "text": value}] if value else []
            return value

        def join(a, b):
            if not a or not b:
                return a or b
            if isinstance(a, str) and isinstance(b, str):
                return a + "\n\n" + b
            return blocks(a) + blocks("\n\n") + blocks(b)

        system, turns = None, []
        expected = "user"
        for raw in messages:
            m = dict(raw)
            role = m["role"]
            content = m.get("content") or ""
            # Lines 12-31 and 112-113 allow only one leading system message.
            if role in ("system", "developer"):
                system = join(system, content)
                continue
            if role == "assistant":
                # Lines 74-90 take thinking as a content block. An empty
                # tool-call turn is valid, an empty plain turn has no text.
                if m.get("reasoning_content"):
                    content = [{"type": "thinking", "thinking": m["reasoning_content"]}] + blocks(content)
                if not content and not m.get("tool_calls"):
                    continue
            m["content"] = content
            # Lines 39-48 ignore tool calls and results for alternation.
            if role == "user" or (role == "assistant" and not m.get("tool_calls")):
                if role != expected:
                    if turns and turns[-1]["role"] == role and not turns[-1].get("tool_calls"):
                        turns[-1]["content"] = join(turns[-1]["content"], content)
                        continue
                    # No adjacent turn to merge. Keep tool history in place.
                    # An empty user string is legal (54), an assistant needs text (74).
                    turns.append({"role": expected, "content": "" if expected == "user" else " "})
                expected = "assistant" if role == "user" else "user"
            turns.append(m)
        if system is not None:
            turns.insert(0, {"role": "system", "content": system})
        return turns

    _one_string = re.compile(r'(\{\s*"\w+"\s*:\s*")(.*?)("\s*\})\s*(?=\ufdd0\[TOOL_CALLS\]|$)', re.S)
    _next_key = re.compile(r'"\s*,\s*"\w+"\s*:')
    _stray_quote = re.compile(r'(\\.)|"', re.S)

    @classmethod
    def escape_quotes(cls, tail, start):
        """The arguments at start with stray quotes escaped, and their end, or None.

        At long contexts the model can write a JSON-style key in the code it passes
        as a string: {"code": "read({ offset": 14 })"}. The lone quote ends the
        string early. With a single string argument only the last quote can be the
        closing one, so every other one is text. Anything that could be read as two
        arguments is left to parse_calls. Nothing is dropped or guessed: the tool gets what
        the model wrote and can report the error to it.
        """
        m = cls._one_string.match(tail, start)
        if not m or cls._next_key.search(m[2]):
            return None
        return m[1] + cls._stray_quote.sub(lambda q: q[1] or '\\"', m[2]) + m[3], m.end()

    @classmethod
    def parse_calls(cls, tail, complete=True):
        # Lines 92-104 repeat a prefix and a JSON object for each call.
        # Decode by JSON extent so a marker inside a string stays data.
        def invalid_constant(value):
            raise ValueError(value)  # Python also accepts NaN and infinities by default.

        def refused(match):
            # The model ended its turn on a call that cannot be read. Hand it to the
            # client as a call that must fail, so that the model hears of it. The
            # arguments are the raw text as one JSON string: valid, but no object. Some
            # clients complete broken JSON and would run a command that was cut short.
            # What follows can be text of this call, so it is never run on its own.
            raw = tail[match.end():].strip().replace(cls.mark, "")
            if not complete or not raw:
                return False
            print("quartz: unreadable arguments in a %s call, sent for the client to refuse" % match[1],
                  file=sys.stderr, flush=True)
            calls.append(_call(match[1], json.dumps(raw, ensure_ascii=False)))
            return True

        calls = []
        decoder = json.JSONDecoder(parse_constant=invalid_constant)
        while tail:
            match = cls._call_prefix.match(tail)
            if not match:
                break
            args = None
            try:
                args, end = decoder.raw_decode(tail, match.end())
                text = tail[match.end():end]
            except (ValueError, RecursionError):
                fixed = cls.escape_quotes(tail, match.end()) if complete else None
                if fixed:
                    text, end = fixed
                    try:
                        args = json.loads(text, parse_constant=invalid_constant)
                        print("quartz: escaped a stray quote in a %s call" % match[1], file=sys.stderr, flush=True)
                    except (ValueError, RecursionError):
                        pass
            if not isinstance(args, dict):
                if refused(match):
                    tail = ""
                break
            calls.append(_call(match[1], text.replace(cls.mark, "")))
            tail = tail[end:].lstrip()
        return calls, tail  # a call cut short stays visible

    def stream(self, think_open, tools, reasoning, content, calls):
        return _MistralStream(self, think_open, tools, reasoning, content, calls)

    def parse(self, text, think_open, tools, complete=True):
        reasoning, content = [], []
        stream = self.stream(think_open, tools, lambda s: reasoning.append(s) or True,
                             lambda s: content.append(s) or True, lambda _: True)
        stream.feed(text)
        calls = stream.close(complete)
        return "".join(reasoning) or None, "".join(content), calls


class _MistralStream:
    def __init__(self, dialect, think_open, tools, reasoning, content, calls):
        self.dialect, self.think = dialect, think_open
        self.send_r, self.send_c = (lambda s, f=f: f(s.replace(dialect.mark, "")) for f in (reasoning, content))
        self.send_calls = calls
        m = self.mark = dialect.mark
        self.markers = (m + "[THINK]", m + "[TOOL_CALLS]") if tools else (m + "[THINK]",)
        self.buf, self.tail = "", []
        self.after_think = False

    def feed(self, s):
        if self.tail:
            self.tail.append(s)
            return True
        self.buf += s
        while self.buf:
            if self.after_think:
                self.buf = self.buf.lstrip("\n")
                if not self.buf:
                    return True
                self.after_think = False
            markers = (self.mark + "[/THINK]",) if self.think else self.markers
            send = self.send_r if self.think else self.send_c
            i, tag = min(((self.buf.index(t), t) for t in markers if t in self.buf), default=(-1, None))
            if tag is None:
                # Hold only the longest suffix that can start a split marker.
                n = len(self.buf) - _held(self.buf, markers)
                out, self.buf = self.buf[:n], self.buf[n:]
                return send(out) if out else True
            if i and not send(self.buf[:i]):
                return False
            if tag == self.mark + "[TOOL_CALLS]":
                self.tail.append(self.buf[i:])
                self.buf = ""
                return True
            self.think = tag == self.mark + "[THINK]"
            self.after_think = not self.think
            self.buf = self.buf[i+len(tag):]
        return True

    def close(self, complete=True):
        if self.buf:
            (self.send_r if self.think else self.send_c)(self.buf)
        calls, raw = self.dialect.parse_calls("".join(self.tail), complete)
        if raw and not self.send_c(raw):
            return []
        if calls:
            self.send_calls(calls)
        return calls


DIALECTS = {"qwen35": Qwen, "qwen4exp": Qwen4, "inkling2_loop": Inkling, "nemochonk": Mistral, "agnes_pro": Qwen}


def for_arch(arch):
    if arch not in DIALECTS:
        raise RuntimeError("no chat dialect for architecture '%s' (quartz/server/dialects.py)" % arch)
    return DIALECTS[arch]()
