"""tools/loop_select_rows.py (CPU, the real tokenizer, no model): a further round's agent rows pass the curator's rules,
never share a repo (or bare repo name) or task with the held-out eval, skip earlier rounds' rows and tasks, keep at most
--group-cap rows per repo (earlier rounds count) and one per task, stop at the token budget and are seeded; Jackrong
rows are think-mode only and skip eval ids, near-duplicate prompts and earlier rounds."""
import json
import sys
from pathlib import Path

import pytest
from test_dsv41_turns import TOK

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import loop_select_rows as S  # noqa: E402

pytestmark = pytest.mark.skipif(not TOK.exists(), reason=f"no DeepSeek-V4.1 tokenizer at {TOK}")
TOOLS = [{"type": "function", "function": {"name": "bash", "description": "run a command",
                                           "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]


def _meta(rid, repo, task, n=900, **kw):
    return {"id": rid, "repo": repo, "task_id": task, "repo_eval_flag": None, "id_eval_flag": False,
            "instr_13g_raw": 0, "row_13g": 0, "row_13g_raw": 0, "args_evalrefs": {}, "out_evalrefs": {},
            "n_tokens_est": n, **kw}


CODE = "def compute_widget_total(items):\n    total = sum(item.price for item in items if item.active)\n" \
       "    return round(total, 2)\n"


def _row(rid, repo, task, word):
    msgs = [{"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": f"Fix issue {word} in {repo}: the parser drops {word} tokens."},
            {"role": "assistant", "content": "", "reasoning_content": f"Look at {word} first.",
             "tool_calls": [{"id": "c0", "type": "function",
                             "function": {"name": "bash", "arguments": json.dumps({"command": f"grep -rn {word} ."})}}]},
            {"role": "tool", "tool_call_id": "c0", "name": "bash", "content": f"src/{word}.py:3: {word} = 1"},
            {"role": "assistant", "content": f"Fixed {word}.", "reasoning_content": "Done."}]
    return {"id": rid, "source": "test/swe", "repo": repo, "task_id": task, "effort": None, "tools": TOOLS,
            "messages": msgs, "n_tokens_est": 900}


def _write(p, rows):
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(p)


def _agent_fixture(tmp_path):
    pools = tmp_path / "pools"
    pools.mkdir()
    spec = [("a1", "org/alpha", "alpha-1"), ("a2", "org/alpha", "alpha-2"), ("a3", "org/alpha", "alpha-3"),
            ("a4", "org/alpha", "alpha-4"), ("a5", "org/alpha", "alpha-5"),  # 5 tasks in one repo: cap 3 - 1 prior
            ("b1", "org/beta", "beta-1"), ("b2", "org/beta", "beta-1"),      # two rollouts of one task: one taken
            ("h1", "org/held", "held-9"), ("h2", "fork/held", "held-8"),     # held-out repo and its bare name
            ("p1", "org/gamma", "gamma-1"),                                  # an earlier round's task
            ("e1", "django/django", "dj-1"),                                 # an eval repo (curator rule)
            ("l1", "org/long", "long-1"),                                    # over the curator's cap
            ("c1", "org/code", "code-1")]   # writes benchmark code: hidden from the raw scan by JSON escapes
    metas = [_meta(r, repo, t) for r, repo, t in spec]
    metas[-3]["repo_eval_flag"] = "full"
    metas[-2]["n_tokens_est"] = 99999
    _write(pools / "scale-swe.meta.jsonl", metas)
    words = ["apple", "banana", "cherry", "damson", "elder", "fig", "grape", "hazel", "iris", "juniper", "kiwi",
             "lemon", "mango"]
    rows = [_row(r, repo, t, w) for (r, repo, t), w in zip(spec, words)]
    rows[-1]["messages"][2]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"command": f"cat > widget.py <<'EOF'\n{CODE}EOF"})
    _write(pools / "scale-swe.pool.jsonl", rows)
    bidx = tmp_path / "bench_index.json"
    bidx.write_text(json.dumps({"repos": {b: ["django/django"] for b in S.SWE_ORG_BENCHES}}))
    held = _write(tmp_path / "heldout.jsonl", [{"repo": "other/held", "task_id": "held-0"}])
    prior = _write(tmp_path / "prior.jsonl", [
        {"source": "agent", "src_id": "old:a0", "repo": "org/alpha", "task_id": "alpha-0", "input_ids": [1, 2, 3]},
        {"source": "agent", "src_id": "old:p1", "repo": "org/gamma", "task_id": "gamma-1", "input_ids": [1, 2, 4]}])
    bench = _write(tmp_path / "bench.jsonl", [{"bench": "lcb", "id": "q1", "repo": None,
                                              "text": "an unrelated benchmark statement " * 5},
                                             {"bench": "mbpp", "id": "m1", "repo": None, "text": CODE}])
    return ["--tokenizer", str(TOK), "--pools", str(pools), "--bench-index", str(bidx), "--heldout", held,
            "--prior-rows", prior, "--bench-jsonl", bench]


def test_agent_selection_rules(tmp_path):
    base = _agent_fixture(tmp_path)
    out = tmp_path / "sel.jsonl"
    assert S.main(["agent", *base, "--budget", "scale-swe=1000000", "--out", str(out)]) == 0
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    ids = {r["id"] for r in rows}
    assert all(r["split"] == "train" for r in rows)
    assert not ids & {"h1", "h2", "p1", "e1", "l1", "c1"}
    assert len(ids & {"a1", "a2", "a3", "a4", "a5"}) == 2  # 3 per repo, the earlier round's row counts
    assert len(ids & {"b1", "b2"}) == 1                     # one row per task
    rep = json.loads(out.with_suffix(".selection.json").read_text())["sources"]["scale-swe"]
    assert rep["rules_first_fail"]["heldout_repo"] == 2 and rep["rules_first_fail"]["prior_round"] == 1
    assert rep["rules_first_fail"]["repo_eval_full"] == 1 and rep["rules_first_fail"]["over_cap"] == 1
    assert rep["skipped"] == {"group_cap": 3, "task_taken": 1, "row_13g_recheck_rendered": 1}
    raw = [json.loads(x) for x in (Path(base[base.index("--pools") + 1]) / "scale-swe.pool.jsonl").open()][-1]
    bg = S.BenchGrams([base[-1]])
    assert bg.hit(S.row_text(raw)) is None  # the raw JSON-escaped arguments hide it from the curator's scan
    out2 = tmp_path / "sel2.jsonl"  # seeded: the same selection again
    S.main(["agent", *base, "--budget", "scale-swe=1000000", "--out", str(out2)])
    assert out2.read_text() == out.read_text()
    out3 = tmp_path / "sel3.jsonl"  # budget: stops once the entry tokens reach it
    S.main(["agent", *base, "--budget", "scale-swe=1", "--out", str(out3)])
    assert len(out3.read_text().splitlines()) == 1
    with pytest.raises(SystemExit, match="never overwrite"):
        S.main(["agent", *base, "--budget", "scale-swe=1", "--out", str(out3)])


def _jr(i, prompt, reasoning="Think about it. " * 20, answer="print(1)"):
    return {"id": f"j{i}", "input": prompt, "output": f"<think>\n{reasoning}</think>\n\n```python\n{answer}\n```"}


def test_jackrong_selection_rules(tmp_path):
    problems = [f"Problem {w}: given {w} numbers on a line, print the sum of every {w} pair modulo {k}, one per line."
                for k, w in enumerate(["red", "green", "blue", "cyan", "teal", "gold", "rose", "sand"])]
    rows = [_jr(i, p) for i, p in enumerate(problems)]
    rows[5] = _jr(5, problems[5], reasoning="long " * 3000)  # its think render does not fit: never a direct fallback
    src = _write(tmp_path / "jr.jsonl", rows)
    excl = tmp_path / "exclude_src_ids.txt"
    excl.write_text("j0\n")
    ev = _write(tmp_path / "ev.jsonl", [{"src_id": "x9", "task": "jackrong_heldout", "prompt": problems[1] + " Fast IO."}])
    prior = _write(tmp_path / "prior.jsonl", [{"source": "jackrong", "src_id": "j2", "input_ids": [1, 2]}])
    out = tmp_path / "think.jsonl"
    assert S.main(["jackrong", "--tokenizer", str(TOK), "--jackrong", src, "--exclude-ids", str(excl),
                   "--eval-sources", ev, "--prior-rows", prior, "--budget", "100000", "--max-tokens", "2048",
                   "--out", str(out)]) == 0
    got = {json.loads(x)["id"] for x in out.read_text().splitlines()}
    assert got == {"j3", "j4", "j6", "j7"}  # j0 excluded id, j1 near-dup of an eval prompt, j2 earlier, j5 too long
    rep = json.loads(out.with_suffix(".selection.json").read_text())
    assert rep["skipped"] == {"eval_id": 1, "near_dup_eval": 1, "prior_round_id": 1, "think_too_long": 1}
    assert all(c["tokens"] <= 2048 for c in rep["chosen"])


def test_jackrong_min_tokens(tmp_path):
    """--min-tokens keeps only long think renders (a long-reasoning round); the upper bound still applies."""
    problems = [f"Task {w}: read {w} integers and print their {w} checksum modulo {k}, then a newline."
                for k, w in enumerate(["oak", "elm", "ash", "fir", "yew"])]
    rows = [_jr(0, problems[0]), _jr(1, problems[1], reasoning="step " * 600), _jr(2, problems[2]),
            _jr(3, problems[3], reasoning="step " * 700), _jr(4, problems[4], reasoning="step " * 3000)]
    src = _write(tmp_path / "jr.jsonl", rows)
    out = tmp_path / "long.jsonl"
    assert S.main(["jackrong", "--tokenizer", str(TOK), "--jackrong", src, "--budget", "100000",
                   "--min-tokens", "400", "--max-tokens", "2048", "--out", str(out)]) == 0
    got = {json.loads(x)["id"] for x in out.read_text().splitlines()}
    assert got == {"j1", "j3"}  # j0 / j2 too short, j4 too long
    rep = json.loads(out.with_suffix(".selection.json").read_text())
    assert rep["skipped"] == {"think_too_short": 2, "think_too_long": 1}
    assert all(400 <= c["tokens"] <= 2048 for c in rep["chosen"])

def test_first_fail_order():
    orgs = ["pallets"]
    m = _meta("x", "pallets/click", "t")
    assert S.first_fail(m, "scale-swe", orgs, 24576) == "repo_eval_org"
    assert S.first_fail(_meta("y", "a/b", "t", n=30000), "scale-swe", orgs, 24576) == "over_cap"
    assert S.first_fail(_meta("z", None, "t", subset="skill_based_easy", native_split="holdout",
                              task_complete_claimed=True), "nemotron", orgs, 12288) == "nemotron_not_train_complete"
    assert S.first_fail(_meta("w", None, "t", language="en"), "lautiss", orgs, 24576) is None
    assert S.group_of("a/b", "t1", "r") == "repo:a/b" and S.group_of(None, "t1", "r") == "task:t1"
