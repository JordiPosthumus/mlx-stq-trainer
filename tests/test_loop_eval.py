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
