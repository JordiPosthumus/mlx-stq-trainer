"""CPU tests of tools/loop_eval.py's scoring on the synthetic looped model (test_loop._model): the scorer's per-item NLL
equals the trainer's log-probs (row_head_tokens) exactly; greedy 'exact' agrees with an independent full-logit argmax;
a choice item's prediction is the argmax over its candidates; the paired statistics and arm parsing."""
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import loop_eval as LE  # noqa: E402
from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx.hc import final_collapse  # noqa: E402
from test_block_synthetic import D  # noqa: E402
from test_loop import V, _all_lora, _model  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def _items():
    g = np.random.default_rng(11)
    out = []
    for i in range(4):
        s = 30 + 3 * i
        ids = [int(x) for x in g.integers(0, V, s + 1)]
        if i % 3 == 0:
            out.append({"id": f"ev{i}", "task": "mmlu", "kind": "choice", "input_ids": ids, "loss_start": s,
                        "candidates": [3, 4, 5, 6], "gold": int(ids[-1]) % 4})
        elif i % 3 == 1:
            out.append({"id": f"ev{i}", "task": "gsm8k_direct", "kind": "greedy", "input_ids": ids,
                        "loss_start": s - 3, "answer_tokens": 3})
        else:
            out.append({"id": f"ev{i}", "task": "nll", "kind": "nll", "input_ids": ids, "loss_start": s - 8})
    return out


@pytest.mark.parametrize("passes", [1, 2])
def test_scores_match_trainer_logprobs_and_argmax(passes):
    m = _model(passes=2)
    lora = _all_lora(m)
    m.set_loop(LP.init_loop(m.spec, lora, D))
    loop = m.loop
    loop["entry"][1]["gs"] = mx.full((4, D), 0.2, dtype=mx.float32)
    m.set_loop(loop)
    m.passes = passes
    items = _items()
    rows = [{"entry": 200 + k, "input_ids": it["input_ids"], "loss_start": it["loss_start"], "i": k}
            for k, it in enumerate(items)]
    hs, pres = m.final_states(rows, lora, 2.0)
    want = m.logprobs_batched(rows, lora, 2.0)
    for it, h, p, lp in zip(items, hs, pres, want):
        sc = LE.head_scores(m, h, p, it)
        assert sc["nll"] == pytest.approx(float(-np.asarray(lp, np.float64).mean()), rel=1e-6, abs=1e-6)
        hidden = final_collapse(h, p, m.norm, m.cfg["rms_norm_eps"])
        ls, s = it["loss_start"], len(it["input_ids"]) - 1
        logits = np.array((hidden[ls - 1:s].astype(mx.bfloat16) @ m.head.T).astype(mx.float32))
        if it["kind"] == "greedy":
            hit = logits.argmax(-1) == np.asarray(it["input_ids"][ls:])
            assert sc["exact"] == bool(hit.all()) and sc["answer_exact"] == bool(hit[:3].all())
        if it["kind"] == "choice":
            assert sc["pred"] == int(np.argmax(logits[0, it["candidates"]]))


def test_sign_test_and_summary():
    assert LE.sign_test_p(0, 0) == 1.0
    assert LE.sign_test_p(10, 0) == pytest.approx(2 / 2 ** 10)
    assert LE.sign_test_p(3, 3) == 1.0
    res = {"base": [{"id": "a", "task": "t", "kind": "choice", "correct": False, "nll": 1.0},
                    {"id": "b", "task": "t", "kind": "choice", "correct": True, "nll": 1.0}],
           "loop": [{"id": "a", "task": "t", "kind": "choice", "correct": True, "nll": 0.5},
                    {"id": "b", "task": "t", "kind": "choice", "correct": True, "nll": 0.8}]}
    s = LE.summarize(res, ["base", "loop"], None)
    assert s["arms"]["loop"]["t"]["acc"] == 1.0 and s["arms"]["base"]["t"]["acc"] == 0.5
    p = s["paired"]["loop_vs_base"]["t"]
    assert (p["wins"], p["losses"], p["nll_improved"]) == (1, 0, 2) and p["nll_delta"] == pytest.approx(-0.35)


def test_parse_arm():
    assert LE.parse_arm("b=base") == {"name": "b", "kind": "base"}
    assert LE.parse_arm("l=loop:runs/x/ckpt/step-000112@3")["T"] == 3
    assert LE.parse_arm("c=adapter:runs/y")["T"] is None
    with pytest.raises(SystemExit):
        LE.parse_arm("nope")


def test_parse_arm_loop0():
    a = LE.parse_arm("z=loop0:runs/x/ckpt/step-000300@2")
    assert a["kind"] == "loop0" and a["T"] == 2


def test_stop_item_scores_the_stop_token_logprob():
    m = _model(passes=2)
    m.set_loop(LP.init_loop(m.spec, _all_lora(m), D))
    m.passes = 1
    g = np.random.default_rng(5)
    ids = [int(x) for x in g.integers(0, V, 25)]
    item = {"id": "s0", "task": "think_stop", "kind": "stop", "input_ids": ids, "loss_start": 10, "stop_id": 7}
    row = {"entry": 900, "input_ids": ids, "loss_start": 10, "i": 0}
    hs, pres = m.final_states([row], {L: {} for L in m.layers}, 2.0)
    sc = LE.head_scores(m, hs[0], pres[0], item)
    hidden = final_collapse(hs[0], pres[0], m.norm, m.cfg["rms_norm_eps"])
    logits = np.array((hidden[9:24].astype(mx.bfloat16) @ m.head.T).astype(mx.float32), np.float64)
    lse = np.log(np.exp(logits - logits.max(-1, keepdims=True)).sum(-1)) + logits.max(-1)
    want = logits[:, 7] - lse
    assert sc["stop_logp"] == pytest.approx(float(want.mean()), abs=1e-4)
    assert sc["stop_logp_last"] == pytest.approx(float(want[-1]), abs=1e-4)
    s = LE.summarize({"a": [sc], "base": [dict(sc, stop_logp=sc["stop_logp"] - 1.0)]}, ["base", "a"], None)
    assert s["arms"]["a"]["think_stop"]["stop_logp"] == pytest.approx(sc["stop_logp"])
    assert s["paired"]["a_vs_base"]["think_stop"]["stop_logp_delta"] == pytest.approx(1.0)


def test_arm_identity_changes_with_checkpoint_depth_and_items(tmp_path):
    m = _model(passes=2)
    m.set_loop(LP.init_loop(m.spec, _all_lora(m), D))
    c1, c2 = tmp_path / "c1", tmp_path / "c2"
    LP.save_loop(c1 / "loop", m.spec, m.loop)
    loop = m.loop
    loop["entry"][1]["gs"] = mx.full((4, D), 0.1, dtype=mx.float32)
    LP.save_loop(c2 / "loop", m.spec, loop)
    a = {"name": "x", "kind": "loop", "path": str(c1), "T": 2}
    base = LE.arm_identity(a, "items1")
    assert base == LE.arm_identity(dict(a), "items1")
    assert base != LE.arm_identity(dict(a, path=str(c2)), "items1")  # another checkpoint (different loop sha)
    assert base != LE.arm_identity(dict(a, T=3), "items1")
    assert base != LE.arm_identity(dict(a, kind="loop0"), "items1")
    assert base != LE.arm_identity(a, "items2")
    assert LE.arm_identity({"name": "b", "kind": "base"}, "items1")["arm"]["kind"] == "base"


# ---------------------------------------------------------------------------------------------- agent trajectories
def _mask_item():
    """A synthetic nll_mask item: [template x6 | reasoning 6..10 | </think> 11 | toolcall 12..15 | eos 16 |
    tool_result 17..24 | content 25..30 | eos 31]."""
    g = np.random.default_rng(13)
    ids = [int(x) for x in g.integers(0, V, 32)]
    segs = [[0, 6, "template"], [6, 11, "asst_reasoning"], [11, 12, "asst_stop"], [12, 16, "asst_toolcall"],
            [16, 17, "asst_eos"], [17, 25, "tool_result"], [25, 31, "asst_content"], [31, 32, "asst_eos"]]
    mask = [0] * 6 + [1] * 11 + [0] * 8 + [1] * 7
    return {"id": "ag0", "task": "agent:swe", "kind": "nll_mask", "input_ids": ids, "loss_start": 6,
            "loss_mask": mask, "segments": segs, "think_spans": [[6, 11]]}


def test_nll_mask_item_scores_per_group():
    m = _model(passes=2)
    m.set_loop(LP.init_loop(m.spec, _all_lora(m), D))
    m.passes = 1
    it = _mask_item()
    row = {"entry": 950, "input_ids": it["input_ids"], "loss_start": 6, "i": 0}
    hs, pres = m.final_states([row], {L: {} for L in m.layers}, 2.0)
    sc = LE.head_scores(m, hs[0], pres[0], it)
    nll = -np.asarray(m.logprobs_batched([row], {L: {} for L in m.layers}, 2.0)[0], np.float64)  # targets 6..31
    rel = lambda a, b: nll[a - 6:b - 6]  # noqa: E731
    want = {"reasoning": rel(6, 12), "toolcall": rel(12, 16), "content": rel(25, 31),
            "all": np.concatenate([rel(6, 17), rel(25, 32)])}
    for g, v in want.items():
        assert sc["tokens_by_group"][g] == len(v)
        assert sc["nll_by_group"][g] == pytest.approx(float(v.mean()), rel=1e-5, abs=1e-6)
        assert sc["nll_sum_by_group"][g] == pytest.approx(float(v.sum()), rel=1e-5, abs=1e-5)
    assert sc["nll"] == pytest.approx(sc["nll_by_group"]["all"]) and sc["n_tokens"] == 18
    no_tc = dict(it, segments=[[0, 6, "template"], [6, 11, "asst_reasoning"], [11, 12, "asst_stop"],
                               [12, 17, "asst_content"], [17, 25, "tool_result"], [25, 32, "asst_content"]])
    sc2 = LE.head_scores(m, hs[0], pres[0], no_tc)
    assert sc2["nll_by_group"]["toolcall"] is None and sc2["tokens_by_group"]["toolcall"] == 0


def test_summary_and_paired_stats_per_group():
    def res(i, base_shift, tc):
        g = {"reasoning": 1.0 + base_shift, "toolcall": (0.5 + base_shift) if tc else None, "content": 2.0,
             "all": 1.2 + base_shift}
        t = {"reasoning": 4, "toolcall": 3 if tc else 0, "content": 5, "all": 13}
        return {"id": f"a{i}", "task": "agent:swe", "kind": "nll_mask", "nll": g["all"], "n_tokens": 13,
                "nll_by_group": g, "tokens_by_group": t,
                "nll_sum_by_group": {k: (g[k] or 0.0) * t[k] for k in g}}
    results = {"base": [res(0, 0.0, True), res(1, 0.0, False), res(2, 0.0, True)],
               "loop": [res(0, -0.2, True), res(1, -0.1, False), res(2, -0.3, True)]}
    s = LE.summarize(results, ["base", "loop"], None)
    gb = s["arms"]["base"]["agent:swe"]["groups"]
    assert gb["toolcall"]["n"] == 2 and gb["toolcall"]["tokens"] == 6 and gb["reasoning"]["n"] == 3
    gl = s["arms"]["loop"]["agent:swe"]["groups"]
    assert gl["reasoning"]["nll"] == pytest.approx(1.0 - 0.2)
    assert gl["toolcall"]["nll_tok"] == pytest.approx(((0.3 * 3) + (0.2 * 3)) / 6)
    p = s["paired"]["loop_vs_base"]["agent:swe"]
    assert p["groups"]["toolcall"]["n"] == 2 and p["groups"]["toolcall"]["nll_delta"] == pytest.approx(-0.25)
    assert p["groups"]["reasoning"]["nll_improved"] == 3 and p["groups"]["content"]["nll_delta"] == 0.0
    assert p["nll_delta"] == pytest.approx(-0.2)


def test_eval_build_agent_items_and_training_exclusion(tmp_path):
    import json
    import subprocess

    from test_dsv41_turns import TOK
    from test_loop_data_build import _traj
    if not TOK.exists():
        pytest.skip(f"no DeepSeek-V4.1 tokenizer at {TOK}")
    tree = Path(__file__).resolve().parent.parent
    trajs = [_traj(i, split="heldout" if i < 3 else "train") for i in range(6)]
    trajs[5]["task_id"] = trajs[0]["task_id"]  # a training row of a held-out task
    f = tmp_path / "agent.jsonl"
    f.write_text("".join(json.dumps(t) + "\n" for t in trajs))
    env = {"PYTHONPATH": str(tree / "src")}
    r = subprocess.run([sys.executable, str(tree / "tools/loop_eval_build.py"), "--tokenizer", str(TOK), "--agent",
                        str(f), "--out", str(tmp_path / "ev")], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    items = [json.loads(x) for x in (tmp_path / "ev/items.jsonl").read_text().splitlines()]
    assert sorted(it["src_id"] for it in items) == ["traj0", "traj1", "traj2"]
    from exl3_mlx import dsv41_turns as DT
    for it in items:
        assert it["kind"] == "nll_mask" and it["task"] == "agent:swe-test"
        labels = DT.labels_of(it["segments"], len(it["input_ids"]))
        assert [int(lab in DT.SUPERVISED) for lab in labels] == it["loss_mask"]
        assert it["prompt_text"].startswith("Task ") and it["task_id"]
    man = json.loads((tmp_path / "ev/manifest.json").read_text())
    assert man["agent"]["items"] == 3 and man["agent"]["modes"]["think"] == 3
    npz = np.load(tmp_path / "ev/rows.npz")
    assert len(npz.files) == 3
    r = subprocess.run([sys.executable, str(tree / "tools/loop_data_build.py"), "--tokenizer", str(TOK), "--source",
                        f"agent:{f}", "--exclude", str(tmp_path / "ev/items.jsonl"), "--max-tokens", "8192",
                        "--out", str(tmp_path / "tr")], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    rows = [json.loads(x) for x in (tmp_path / "tr/rows.jsonl").read_text().splitlines()]
    assert sorted(x["src_id"] for x in rows) == ["traj3", "traj4"]  # traj5 shares a held-out task_id


def test_batches_by_rows_and_by_token_budget():
    import loop_eval as LE
    rows = [{"input_ids": [0] * (n + 1)} for n in (100, 200, 30000, 50, 50, 900)]
    assert LE.batches(rows, 2) == [(0, 2), (2, 4), (4, 6)]
    assert LE.batches(rows, 2, 1000) == [(0, 2), (2, 3), (3, 6)]  # a row over the budget alone, order kept
    assert LE.batches([], 2, 1000) == []
