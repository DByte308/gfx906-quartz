"""CPU-only Mistral v15 chat checks. Run with python3 tests/python/test_mistral_dialect.py."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "quartz/server"))
import dialects
import quartz_server as server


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
                (invalid, (None, invalid, [])),
                (first + cut, (None, cut, [json.loads(args)])),
                ("[TOOL_CALLS]read[ARGS]bad", (None, "[TOOL_CALLS]read[ARGS]bad", [])),
                ("[TOOL_", (None, "[TOOL_", []))]:
            def check(reason, content, calls):
                self.assertEqual(len({c["id"] for c in calls}), len(calls))
                self.assertTrue(all(c["function"]["name"] == "read" for c in calls))
                self.assertEqual((reason, content, [json.loads(c["function"]["arguments"]) for c in calls]), expected)
            complete = not raw.endswith(cut)
            check(*self.d.parse(raw, False, self.tools, complete))
            for parts in [list(raw)] + [[raw[:i], raw[i:]] for i in range(len(raw)+1)]:
                reason, content, calls = [], [], []
                stream = self.d.stream(False, self.tools, lambda s: reason.append(s) or True,
                                       lambda s: content.append(s) or True, lambda cs: calls.extend(cs) or True)
                for part in parts:
                    self.assertTrue(stream.feed(part))
                self.assertEqual(stream.close(complete), calls)
                check("".join(reason) or None, "".join(content), calls)


if __name__ == "__main__":
    unittest.main()
