#!/usr/bin/env python3
"""Exercise structured output against a running Quartz server on any of the four models."""
import json
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def shape(index):
    return {"type": "object", "properties": {"index": {"const": index}, "text": {"const": "violet"}},
            "required": ["index", "text"], "additionalProperties": False}


def post(url, body, expected=200):
    path = "chat/completions" if "messages" in body else "completions"
    req = urllib.request.Request(url.rstrip("/") + "/v1/" + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=90) as res:
            status, data = res.status, res.read().decode()
    except urllib.error.HTTPError as exc:
        status, data = exc.code, exc.read().decode()
    assert status == expected, (status, data[:200])
    if status != 200:
        assert "error" in json.loads(data)
        return
    if body.get("stream"):
        events = [line[6:] for line in data.splitlines() if line.startswith("data: ")]
        assert events.pop() == "[DONE]"
        chunks = [json.loads(event) for event in events]
        assert all("error" not in part for part in chunks)
        result = chunks[-1]
        text = "".join(part["choices"][0]["delta"].get("content") or "" for part in chunks)
    else:
        result = json.loads(data)
        choice = result["choices"][0]
        text = choice["message"]["content"] if "message" in choice else choice["text"]
    assert not result.get("quartz_note"), result.get("quartz_note")
    assert len(result["tokens"]) == result["usage"]["completion_tokens"]
    return text, result["tokens"], result["choices"][0]["finish_reason"]


def main(url):
    base = dict(temperature=0, max_tokens=440, return_tokens=True)
    chat = dict(base, reasoning_effort="high",
                response_format={"type": "json_schema", "json_schema": {"name": "test", "schema": shape(7)}})
    for budget in (0, 1, 12, 256):
        prompt = "What is 7 plus 8?" if budget == 256 else "Give the colors of the rainbow as Markdown, no JSON."
        req = dict(chat, messages=[dict(role="user", content=prompt)], thinking_budget_tokens=budget)
        plain = post(url, req)
        assert plain[2] == "stop" and json.loads(plain[0]) == {"index": 7, "text": "violet"}
        assert plain == post(url, dict(req, stream=True)), budget

    # Exercise the verification row after an accepted draft with a free key.
    req = dict(base, messages=[dict(role="user", content="Give a JSON object with a count of 3.")],
               reasoning_effort="low", thinking_budget_tokens=12, response_format={"type": "json_object"})
    text, _, finish = post(url, req)
    assert finish == "stop" and isinstance(json.loads(text), dict)

    raw = dict(base, prompt="Write a short poem about the moon in free verse. Here is the poem:")

    def check(i):
        text, _, finish = post(url, dict(raw, json_schema=shape(i), temperature=0.7 if i % 2 else 0, seed=17))
        assert finish == "stop" and json.loads(text) == {"index": i, "text": "violet"}

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(check, range(4)))
    for field, reason in [({"stop": ["violet"]}, "stop_string"), ({"max_tokens": 1}, "length")]:
        assert post(url, dict(raw, json_schema=shape(7), **field))[2] == reason
    post(url, dict(raw, json_schema=dict(shape(7), additionalProperties=True)), 400)
    post(url, dict(raw, json_schema={"type": "array", "uniqueItems": True}), 400)
    print("structured output PASS")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080")
