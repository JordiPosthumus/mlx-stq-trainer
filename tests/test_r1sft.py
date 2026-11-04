"""CPU tests for tools/r1sft_r0_train.py (kforge PLAN_ROUND1): loader asserts, code-span cotangent, held-out read."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import r1sft_r0_train as S  # noqa: E402


def _write(tmp, rows, meta):
    p = tmp / "r.rows.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    Path(str(p) + ".meta.json").write_text(json.dumps(meta))
    return p


def _row(n_prompt, n_ans, seed):
    ids = list(range(10 + seed, 10 + seed + n_prompt + n_ans - 1)) + [S.EOS]
    return {"input_ids": ids, "loss_start": n_prompt}


def _idx(rows):
    return {S.T.tokens_hex(r["input_ids"][:-1]): Path("/e") for r in rows}


def test_loader_groups_and_asserts(tmp_path):
    rows = [_row(5, 10, 0), _row(5, 12, 1), _row(6, 8, 2)]
    meta = [{"task": "t0", "group": 0, "role": "pos", "tokens": 10, "code_span": [2, 8], "code_spans_nocomment": [[2, 4], [5, 8]]},
            {"task": "t0", "group": 0, "role": "pos", "tokens": 12, "code_span": [1, 9], "code_spans_nocomment": [[1, 9]]},
            {"task": "t1", "group": 1, "role": "pos", "tokens": 8, "code_span": [0, 6], "code_spans_nocomment": [[0, 6]]}]
    p = _write(tmp_path, rows, meta)
    g, sha = S.load_sft_groups(p, _idx(rows), 6145)
    assert [len(x) for x in g] == [2, 1] and len(sha) == 64
    bad = [dict(m) for m in meta]
    bad[0]["tokens"] = 99
    with pytest.raises(SystemExit):
        S.load_sft_groups(_write(tmp_path, rows, bad), _idx(rows), 6145)
    bad = [dict(m) for m in meta]
    bad[2]["code_span"] = [0, 8]  # covers EOS
    with pytest.raises(SystemExit):
        S.load_sft_groups(_write(tmp_path, rows, bad), _idx(rows), 6145)
    with pytest.raises(SystemExit):  # no prefix entry
        S.load_sft_groups(_write(tmp_path, rows, meta), {}, 6145)
    bad = [dict(m) for m in meta]
    bad[1]["group"] = 1
    bad[2]["group"] = 0  # group 0 split by group 1
    with pytest.raises(SystemExit):
        S.load_sft_groups(_write(tmp_path, rows, bad), _idx(rows), 6145)


def test_sft_code_scale_only_code_tokens():
    w = S.sft_code_scale(10, [(2, 4), (6, 8)], 2)(None)
    assert w.dtype == np.float32 and w.shape == (10,)
    assert np.all(w[[0, 1, 4, 5, 8, 9]] == 0)
    np.testing.assert_allclose(w[[2, 3, 6, 7]], 1 / (4 * 2))
    np.testing.assert_allclose(w.sum(), 0.5)


class _FakeModel:
    def __init__(self, shift):
        self.shift = shift

    def logprob(self, row, lora, scale):
        n = len(row["input_ids"]) - row["loss_start"]
        base = -np.ones(n, np.float32)
        return base + (self.shift.get((row["task"], row["role"]), 0.0) if scale else 0.0)


def test_heldout_read_signs_and_style(monkeypatch):
    rows = []
    for t in range(4):
        for role in ("pos", "neg"):
            rows.append({"i": len(rows), "input_ids": list(range(t * 50 + (role == "neg") * 20, t * 50 + 20 + (role == "neg") * 20)) + [1],
                         "loss_start": 5, "task": f"t{t}", "role": role, "neg_class": "incorrect", "format_clean": True,
                         "code_span": (3, 10)})
    groups = [[rows[2 * t], rows[2 * t + 1]] for t in range(4)]
    ref = {S.R0.row_id(r): -np.ones(len(r["input_ids"]) - r["loss_start"], np.float32) for r in rows}
    m = _FakeModel({(f"t{t}", "pos"): 0.1 for t in range(4)})
    rd = S.heldout_read(m, groups, None, 2.0, ref)
    assert rd["heldout"]["D"] == pytest.approx(0.1, abs=1e-6)
    assert rd["heldout"]["p_signflip"] == pytest.approx(1 / 16)
    # uniform shift on the positive: prose and code move equally
    assert rd["style"]["dP_prose"] == pytest.approx(0.1, abs=1e-6)
    assert rd["style"]["dP_code"] == pytest.approx(0.1, abs=1e-6)
    z = S.heldout_read(m, groups, None, 0.0, ref)
    assert z["heldout"]["D"] == 0.0 and z["style"]["dP_prose"] == 0.0


def test_train_contrast_uses_code_span_only():
    def row(t, role, n0):
        return {"i": n0, "input_ids": list(range(n0, n0 + 20)) + [1], "loss_start": 5, "task": t, "role": role,
                "code_span": (3, 10)}
    g = [row("t0", "pos", 0), row("t0", "neg", 100)]
    ref = {S.R0.row_id(r): -np.ones(16, np.float32) for r in g}

    class M:
        def logprob(self, r, lora, scale):
            lp = -np.ones(16, np.float32)
            if r["role"] == "pos":
                lp[3:10] += 0.2   # code span only
                lp[12:] += 5.0    # outside the code span: must not count
            return lp
    assert S.train_contrast(M(), [g], None, 2.0, ref) == pytest.approx(0.2, abs=1e-6)
