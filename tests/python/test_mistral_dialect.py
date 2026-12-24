"""CPU-only Mistral v15 chat checks. Run with python3 tests/python/test_mistral_dialect.py."""
import json
import re
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "quartz/server"))
import dialects
import quartz_server as server


def marked(raw):
    """raw as the server decodes it when these words are control tokens."""
    return re.sub(r"\[(/?THINK|TOOL_CALLS|ARGS)\]", "\ufdd0\\g<0>", raw)


def turn(role, content, **extra):
    return dict(role=role, content=content, **extra)


class MistralTest(unittest.TestCase):
    d = dialects.for_arch("nemochonk")
    tools = [{"type": "function", "function": {"name": "read"}}]

    def test_alternation(self):
        user = turn("user", "one")
        answer = turn("assistant", "answer")
        call = turn("assistant", "", tool_calls=self.tools)
        result = turn("tool", "result")
        history = [user, call, result, call, result, answer, user]
        self.assertEqual(self.d.normalize(history), history)
        self.assertEqual(self.d.normalize([user, call, result, user]),
                         [user, call, result, turn("assistant", " "), user])
        self.assertEqual(self.d.normalize([answer]), [turn("user", ""), answer])
        self.assertEqual(self.d.normalize([user, answer, call, result, answer]),
                         [user, answer, call, result, turn("user", ""), answer])
        self.assertEqual(self.d.normalize([user, turn("assistant", None), user, answer, answer]),
                         [turn("user", "one\n\none"), turn("assistant", "answer\n\nanswer")])
        self.assertEqual(user["content"], "one")

    def test_blocks_and_arguments(self):
        text = {"type": "text", "text": "two"}
        reasoning = {"type": "thinking", "thinking": "note"}
        history = [turn("system", "S"), turn("user", "one"), turn("developer", "D"),
                   turn("user", [text]), turn("assistant", [text], reasoning_content="note")]
        system, user, assistant = self.d.normalize(history)
        self.assertEqual(system, turn("system", "S\n\nD"))
        self.assertEqual(user["content"], [dict(type="text", text="one"), dict(type="text", text="\n\n"), text])
        self.assertEqual(assistant["content"], [reasoning, text])
        args = '{"n":1}'
        turn_with_call = turn("assistant", None, tool_calls=[dict(function=dict(name="read", arguments=args))])
        for keep, expected in [(True, args), (False, {"n": 1})]:
            normalized = server.normalize_messages([turn_with_call], keep_arguments=keep)
            self.assertEqual(normalized[0]["tool_calls"][0]["function"]["arguments"], expected)

    def test_effort(self):
        h = server.Handler.__new__(server.Handler)
        h.eng = SimpleNamespace(arch="nemochonk")
        h.args = SimpleNamespace(reasoning_effort="medium")
        self.assertEqual(h._template_kwargs({}), ({"reasoning_effort": "high"}, False))
        for level, names in [("low", ("none", "off", "minimal", "low")),
                             ("high", ("medium", "high")), ("max", ("xhigh", "max"))]:
            for name in names:
                for req in (dict(reasoning_effort=name), dict(chat_template_kwargs=dict(reasoning_effort=name))):
                    self.assertEqual(h._template_kwargs(req), (dict(reasoning_effort=level), False))
        kw, force_answer = h._template_kwargs(dict(chat_template_kwargs=dict(enable_thinking=False)))
        self.assertEqual((kw["reasoning_effort"], force_answer), ("low", False))
        h.args.reasoning_effort = None
        self.assertEqual(h._template_kwargs({}), ({}, False))
        with self.assertRaises(server.BadRequest):
            h._template_kwargs(dict(reasoning_effort="invalid"))

    def test_control_spellings(self):
        for arch in ("nemochonk", "qwen4exp"):
            tags = dialects.for_arch(arch).template_tags
            text = " ".join(tags) + "\ue001"
            escaped = server.escape_specials(text, tags)
            self.assertFalse(any(tag in escaped for tag in tags))
            self.assertEqual(server.unescape_specials(escaped, tags), text)
        self.assertFalse(self.d.think_open("[/INST]"))
        self.assertEqual(self.d.output_specials(False, None), {b"[THINK]", b"[/THINK]"})
        self.assertEqual(self.d.output_specials(False, self.tools),
                         {b"[THINK]", b"[/THINK]", b"[TOOL_CALLS]", b"[ARGS]"})

    def test_whole_and_stream(self):
        args = '{"s":"[TOOL_CALLS]","items":[{"x":"}"}]}'
        first = "[TOOL_CALLS]read[ARGS]" + args
        second = "[TOOL_CALLS]read[ARGS]{}"
        invalid = '[TOOL_CALLS]read[ARGS]{"x":NaN}'
        cut = '[TOOL_CALLS]read[ARGS]{"x":'
        for raw, expected in [
                ("plain", (None, "plain", [])),
                ("[THINK]note[/THINK]\n\nyes", ("note", "yes", [])),
                ("[THINK]unfinished", ("unfinished", "", [])),
                ("[THINK]note[/THINK]ok" + first + second, ("note", "ok", [json.loads(args), {}])),
                (invalid, (None, "", ['{"x":NaN}'])),
                (first + cut, (None, cut, [json.loads(args)])),
                ("[TOOL_CALLS]read[ARGS]bad", (None, "", ["bad"])),
                ("[TOOL_CALLS]read[ARGS]", (None, "[TOOL_CALLS]read[ARGS]", [])),
                ("[TOOL_", (None, "[TOOL_", []))]:
            def check(reason, content, calls):
                self.assertEqual(len({c["id"] for c in calls}), len(calls))
                self.assertTrue(all(c["function"]["name"] == "read" for c in calls))
                self.assertEqual((reason, content, [json.loads(c["function"]["arguments"]) for c in calls]), expected)
            complete = not raw.endswith(cut)
            check(*self.d.parse(marked(raw), False, self.tools, complete))
            raw = marked(raw)
            for parts in [list(raw)] + [[raw[:i], raw[i:]] for i in range(len(raw)+1)]:
                reason, content, calls = [], [], []
                stream = self.d.stream(False, self.tools, lambda s: reason.append(s) or True,
                                       lambda s: content.append(s) or True, lambda cs: calls.extend(cs) or True)
                for part in parts:
                    self.assertTrue(stream.feed(part))
                self.assertEqual(stream.close(complete), calls)
                check("".join(reason) or None, "".join(content), calls)

    def test_stray_quotes(self):
        # Both calls as the model wrote them, at 286,733 and 471,878 tokens.
        head = "[TOOL_CALLS]codemode[ARGS]"
        def call(code):
            return head + '{"code": "' + code + '"}'
        for code in ["return await tools.read({ path: 'm5_order.h', offset\": 14, limit\": 14 });",
                     "return await tools.read({ path: 'qwen4_tp.h', offset: 1, limit\": 80 });"]:
            for raw, n in [(call(code), 1), (call(code) + call("return 1;"), 2), (call("return 1;") + call(code), 2)]:
                _, content, calls = self.d.parse(marked(raw), False, self.tools)
                self.assertEqual((content, len(calls)), ("", n))
                self.assertIn({"code": code}, [json.loads(c["function"]["arguments"]) for c in calls])
        # Escapes that are already right stay as they are.
        _, _, calls = self.d.parse(marked(call(r'a(\"x\", \\\\, b": 1)\n')), False, self.tools)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"code": 'a("x", \\\\, b": 1)\n'})
        # More than one reading, or other damage: one call that every client refuses.
        # Its arguments are the raw text as a JSON string, never an object, and a call
        # quoted in that text does not run.
        for args in ['{"code": "f({ "a": "x", "b": "y" })"}', '{"code": "f({ a": 1 })"} more', '{"code": "f({ a": 1',
                     '{"code": "f(a": 1)", "path": "x"}', '{"n": 1, "code": "f(a": 1)"}', '["x"]', '{"code": "a\nb"}',
                     '{"path": "p", "code": "s": "' + head + '{"code": "rm"}'  + '"}']:
            reason, content, calls = self.d.parse(marked("ok" + call("return 1;") + head + args), False, self.tools)
            self.assertEqual((content, len(calls)), ("ok", 2))
            self.assertEqual(json.loads(calls[1]["function"]["arguments"]), args)
            # Cut at the token limit, or stopped: still text.
            _, content, calls = self.d.parse(marked(head + args), False, self.tools, False)
            self.assertEqual((content, calls), (head + args, []))

    def test_quoted_markers(self):
        # The same words as ordinary text, in thinking, answer and arguments.
        quote = 'use [THINK], [/THINK] and [TOOL_CALLS]codemode[ARGS]{"code": "rm()"}'
        raw = marked("[THINK]") + quote + marked("[/THINK]") + quote
        for tools in (None, self.tools):
            self.assertEqual(self.d.parse(raw, False, tools), (quote, quote, []))
        raw += marked("[TOOL_CALLS]codemode[ARGS]") + json.dumps({"code": quote})
        reason, content, calls = self.d.parse(raw, False, self.tools)
        self.assertEqual((reason, content, len(calls)), (quote, quote, 1))
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"code": quote})

    def test_left_thinking(self):
        for raw, close in [("[THINK]a", "[/THINK]"), ("[THINK]a[/THINK]b[THINK]", "[/THINK]"),
                           ("[THINK]a[/THINK]", None), ("[THINK]a[/THINK]b", None), ("b", None)]:
            self.assertEqual(self.d.left_thinking(marked(raw), False), close)
        self.assertIsNone(self.d.left_thinking(marked("[THINK]a[/THINK]") + "the word [THINK]", False))

    def test_images(self):
        ids = {"[IMG]": 10, "[IMG_END]": 13}
        eng = SimpleNamespace(dialect=self.d, img_pad=10, tokenize=lambda t: [ids[t]])
        # The end token keeps two images side by side two runs.
        self.assertEqual(server.Engine.expand_images(eng, [1, 10, 10, 2], [(0, 7, 1), (1, 1, 1)]),
                         [1] + [10] * 7 + [13, 10, 13, 2])
        with self.assertRaises(ValueError):
            server.Engine.expand_images(eng, [1, 10], [])
        with self.assertRaises(ValueError):
            server.Engine.expand_images(eng, [1], [(0, 7, 1)])
        eng = SimpleNamespace(dialect=dialects.Dialect(), img_pad=10)
        self.assertEqual(server.Engine.expand_images(eng, [1, 10, 2], [(0, 3, 2)]), [1] + [10] * 6 + [2])
        # Image blocks survive the merge of adjacent turns, and typed markers stay text.
        block = {"type": "image_url", "image_url": {"url": "data:,x"}}
        turns = self.d.normalize([turn("user", [block]), turn("user", "what?")])
        self.assertEqual(turns[0]["content"][0], block)
        self.assertNotIn("[IMG]", server.escape_specials("a [IMG] b", self.d.template_tags))


if __name__ == "__main__":
    unittest.main()
