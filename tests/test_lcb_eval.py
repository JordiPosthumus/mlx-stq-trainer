"""tools/bench/lcb_eval.py: the looped-Qwen LiveCodeBench grader (functional + stdin), the sandbox around model code,
the stratified subset, and one end-to-end run against a fake OpenAI chat server."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "bench"))
import lcb_eval as E  # noqa: E402


def _stdin_item(qid="s1", difficulty="medium", platform="atcoder"):
    return {"question_id": qid, "difficulty": difficulty, "platform": platform, "starter_code": "",
            "question_content": "Read two ints, print their sum.", "metadata": "{}",
            "public_test_cases": json.dumps([{"input": "1 2\n", "output": "3\n", "testtype": "stdin"}]),
            "private_test_cases": json.dumps([{"input": "5 7\n", "output": "12\n", "testtype": "stdin"}])}


def _fn_item():
    return {"question_id": "f1", "difficulty": "hard", "platform": "leetcode",
            "starter_code": "class Solution:\n    def add(self, a: int, b: int) -> int:\n        ",
            "question_content": "Return a+b.", "metadata": json.dumps({"func_name": "add"}),
            "public_test_cases": json.dumps([{"input": "1\n2", "output": "3", "testtype": "functional"}]),
            "private_test_cases": json.dumps([{"input": "-4\n9", "output": "5", "testtype": "functional"}])}


def test_grader_stdin_and_functional():
    assert E.grade_livecodebench(_stdin_item(), "a,b=map(int,input().split())\nprint(a+b)")
    assert not E.grade_livecodebench(_stdin_item(), "a,b=map(int,input().split())\nprint(a-b)")
    assert E.grade_livecodebench(_fn_item(), "class Solution:\n    def add(self, a, b):\n        return a + b")
    assert not E.grade_livecodebench(_fn_item(), "class Solution:\n    def add(self, a, b):\n        return a * b")
    assert not E.grade_livecodebench(_stdin_item(), None)
    assert E.extract_code("text\n```python\nprint(1)\n```\nmore", thinking=False) == "print(1)"
    assert "class Solution" in E.build_lcb_prompt(_fn_item()) and "standard input" in E.build_lcb_prompt(_stdin_item())


@pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec is macOS only")
def test_model_code_is_sandboxed(tmp_path):
    net = ("import socket\ns=socket.create_connection(('1.1.1.1',53),timeout=2)\n"
           "a,b=map(int,input().split())\nprint(a+b)")
    assert not E.grade_livecodebench(_stdin_item(), net)  # no network
    target = Path.home() / f".lcb_sandbox_probe_{tmp_path.name}"
    write = f"open({str(target)!r},'w').write('x')\na,b=map(int,input().split())\nprint(a+b)"
    assert not E.grade_livecodebench(_stdin_item(), write) and not target.exists()  # no writes outside temp


def test_subset_is_stratified_and_deterministic():
    items = [_stdin_item(f"a{i}", "medium", "atcoder") for i in range(40)] + \
            [_stdin_item(f"b{i}", "hard", "leetcode") for i in range(20)] + \
            [_stdin_item(f"c{i}", "easy", "atcoder") for i in range(30)]
    s = E.select_subset(items, 15, 1)
    assert s == E.select_subset(items, 15, 1) and len(s) == 15
    assert sum(x.startswith("a") for x in s) == 10 and sum(x.startswith("b") for x in s) == 5  # easy excluded


def test_end_to_end_against_a_fake_server(tmp_path):
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = json.dumps({"data": [{"id": "dsv41"}]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(req)
            body = json.dumps({"choices": [{"finish_reason": "stop", "message": {
                "content": "```python\na,b=map(int,input().split())\nprint(a+b)\n```", "reasoning_content": "think"}}],
                "usage": {"completion_tokens": 42}}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    probs = tmp_path / "p.jsonl"
    probs.write_text(json.dumps(_stdin_item("s1")) + "\n" + json.dumps(_stdin_item("s2")) + "\n")
    out = tmp_path / "out"
    args = ["--problems", str(probs), "--server", f"http://127.0.0.1:{srv.server_port}", "--arm", "base",
            "--out", str(out)]
    E.main(args)
    srv.shutdown()
    summ = json.loads((out / "summary.json").read_text())
    assert summ["n"] == 2 and summ["pass_at_1"] == 1.0 and summ["cap_hits"] == 0
    assert seen[0]["reasoning_effort"] == "high" and seen[0]["max_tokens"] == 32768 and seen[0]["temperature"] == 1.0
    assert "top_k" not in seen[0] and seen[0]["model"] == "dsv41"
    rec = json.loads((out / "results.jsonl").read_text().splitlines()[0])
    assert rec["reasoning_chars"] == 5 and rec["reasoning_tail"] == "think"
    E.main(args)  # resumable: nothing re-requested (server is down)
    assert len((out / "results.jsonl").read_text().splitlines()) == 2


def test_ids_file_order_is_the_run_order(tmp_path, monkeypatch):
    probs = tmp_path / "p.jsonl"
    probs.write_text("".join(json.dumps(_stdin_item(q)) + "\n" for q in ("a", "b", "c")))
    ids = tmp_path / "ids.txt"
    ids.write_text("c\na\nc\n")
    seen = []
    reply = {"choices": [{"finish_reason": "stop", "message": {
        "content": "```python\na,b=map(int,input().split())\nprint(a+b)\n```"}}], "usage": {"completion_tokens": 1}}
    monkeypatch.setattr(E, "chat", lambda server, model, prompt, a: seen.append(prompt) or reply)
    E.main(["--problems", str(probs), "--ids", str(ids), "--model", "m", "--out", str(tmp_path / "o")])
    order = [json.loads(x)["question_id"] for x in (tmp_path / "o" / "results.jsonl").read_text().splitlines()]
    assert order == ["c", "a"]


def test_request_errors_are_retried_not_scored(tmp_path, monkeypatch):
    probs = tmp_path / "p.jsonl"
    probs.write_text("".join(json.dumps(_stdin_item(q)) + "\n" for q in ("a", "b")))
    calls = {"n": 0}
    reply = {"choices": [{"finish_reason": "stop", "message": {
        "content": "```python\na,b=map(int,input().split())\nprint(a+b)\n```"}}], "usage": {"completion_tokens": 1}}

    def flaky(server, model, prompt, a):
        calls["n"] += 1
        if "FAILME" in prompt and calls["n"] < 50:
            raise OSError("HTTP Error 429")
        return reply
    monkeypatch.setattr(E, "chat", flaky)
    monkeypatch.setattr(E.time, "sleep", lambda s: None)
    out = tmp_path / "o"
    args = ["--problems", str(probs), "--model", "m", "--out", str(out), "--retries", "1"]
    probs.write_text(json.dumps(_stdin_item("a")) + "\n" + json.dumps(dict(_stdin_item("z"), question_content="FAILME")) + "\n")
    with pytest.raises(SystemExit) as ex:
        E.main(args)
    assert ex.value.code == 3  # unanswered problems: the run does not look finished
    rows = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    assert [r["question_id"] for r in rows] == ["a"]  # the failed request is not a (wrong) result
    assert (out / "errors.jsonl").exists()
    assert json.loads((out / "summary.json").read_text())["n"] == 1
    calls["n"] = 100  # the API recovers: the resume requests only the missing item
    E.main(args)
    rows = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    assert sorted(r["question_id"] for r in rows) == ["a", "z"]


def test_regrade_writes_new_files_only(tmp_path):
    probs = tmp_path / "p.jsonl"
    probs.write_text(json.dumps(_stdin_item("a")) + "\n")
    out = tmp_path / "o"
    out.mkdir()
    rec = {"question_id": "a", "arm": "x", "difficulty": "medium", "platform": "atcoder", "passed": False,
           "cap_hit": False, "finish_reason": "stop", "completion_tokens": 1, "wall_s": 1.0, "error": None,
           "content": "```python\na,b=map(int,input().split())\nprint(a+b)\n```", "reasoning_chars": 0}
    (out / "results.jsonl").write_text(json.dumps(rec) + "\n")
    E.main(["--problems", str(probs), "--out", str(out), "--regrade"])
    assert json.loads((out / "results.jsonl").read_text())["passed"] is False  # untouched
    summ = json.loads((out / "summary.regraded.json").read_text())
    assert summ["pass"] == 1 and summ["regrade_changed"] == ["a"]


def test_lenient_code_takes_the_last_complete_block_and_skips_placeholders():
    from tools.bench import lcb_eval as L
    reasoning = ("think...\n```python\nimport sys\nn = int(input())\nprint(n * 2)\n```\nNow final.\n"
                 "```python\n...\n```\nLet's output.\n```python\n...\n```\nDone.")
    code = L.lenient_code(reasoning)
    assert code is not None and "print(n * 2)" in code
    assert L.lenient_code("no code here") is None
    assert L.lenient_code("```python\n...\n```") is None


def test_lenient_pass_uses_content_when_present_and_reasoning_when_empty():
    from tools.bench import lcb_eval as L
    graded = []
    def fake_grade(item, code):
        graded.append(code)
        return "print(n * 2)" in code
    r_code = "```python\nimport sys\nn = int(input())\nprint(n * 2)\n```"
    assert L.lenient_pass({}, "```python\nprint(1)\n```", r_code, True, grade=fake_grade) == (True, "content")
    assert graded == []  # content had code: the strict verdict is reused, nothing regraded
    assert L.lenient_pass({}, "", r_code, False, grade=fake_grade) == (True, "reasoning")
    assert L.lenient_pass({}, "", "nothing", False, grade=fake_grade) == (False, None)


def test_summary_counts_empty_answers_and_lenient_passes():
    from tools.bench import lcb_eval as L
    rs = [dict(passed=True, cap_hit=False, completion_tokens=10, wall_s=1, difficulty="hard", platform="x",
               content="```python\nprint(1)\n```", passed_lenient=True),
          dict(passed=False, cap_hit=False, completion_tokens=10, wall_s=1, difficulty="hard", platform="x",
               content="", passed_lenient=True)]
    s = L.summarize(rs)
    assert s["pass"] == 1 and s["pass_lenient"] == 2 and s["empty_answers"] == 1
