"""CPU tests for the Move B variant of tools/b20_r0_train.py (`--objective ipo_code --variant MB1`, PREREG_MB): the
pre-registration and its refusals (and the sft objectives refusing the ipo flags), the grouped-row and pair held-out
loaders (+ refusals), the schedule, the ipo step against tools/r0b_objective.py and against r0_train.ipo_step_grads
(same cotangents, same grads, bitwise), finite-difference checks of dL/dc, of the token cotangent and of the adapter
gradient, the pair read, and END-TO-END main() runs on test_b20_sft_diff's FakeB20 harness (full run, fast flags,
coefficient-pass modes, coupling / provenance stops, power-stop + --resume). No pack, no GPU."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import b20_r0_train as B  # noqa: E402
import r0b_objective as OB  # noqa: E402
import test_b20_sft_diff as H  # noqa: E402

from exl3_mlx import block  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402

MB_SITES = ("wq_a", "wq_b", "wo_b")
rid = B.R0.row_id


class FakeIPO(H.FakeB20):
    """FakeB20 + the forward-only batched twin and a record of every grad-pass cotangent."""
    cots = []
    batched_offset = 0.0     # added to logprobs_batched only (a coefficient path that differs from the grad pass)
    ref_offset = 0.0         # added to logprobs_batched at scale 0 only (references from another path)

    def logprobs_batched(self, rows, lora, scale):
        off = np.float32(self.batched_offset + (self.ref_offset if scale == 0.0 else 0.0))
        return [(self.logprob(r, lora, scale) + off).astype(np.float32) for r in rows]

    def row_grads(self, row, lora, scale, fn):
        g, info = super().row_grads(row, lora, scale, fn)
        FakeIPO.cots.append((row["i"], row["role"], np.asarray(info["cot"], np.float32).copy()))
        return g, info


def _argv(**over):
    base = {"--pack": "p", "--entries": "e", "--data": "d", "--arm": "MB1", "--data-sha": "x",
            "--train-bindings": "b", "--heldout-data": "h", "--heldout-groups": "g", "--base-identity": "i",
            "--out": "o", "--lr": "5e-5", "--objective": "ipo_code", "--variant": "MB1",
            "--pair-heldout": "ph", "--pair-heldout-sha": "s"}
    base.update(over)
    return [t for k, v in base.items() for t in (k, v) if v is not None]


# ------------------------------------------------------------------------------------------------ prereg
def test_prereg_mb_values_and_lora_shape():
    P = B.PREREG_MB
    assert P["variant_lora"] == {"MB1": {"sites": "wq_a,wq_b,wo_b", "rank": 16, "alpha": 32.0, "lr_choices": (5e-5, 1e-4)}}
    assert P["variant_lora"]["MB1"]["sites"] == B.PREREG_RT["variant_lora"]["RT1-P"]["sites"]  # RT1-P's adapter shape
    assert (P["ipo_tau"], P["ipo_anchor_lambda"]) == (0.05, 1.0) == (B.R0.ROUND0B_PREREG["ipo_tau"],
                                                                      B.R0.ROUND0B_PREREG["ipo_anchor_lambda"])
    assert P["groups_per_step"] == 4 and P["epochs"] == 1 and P["objective"] == "ipo_code"
    for k in ("layers", "boundary", "frozen_spec_layers", "seed", "data_seed", "rows_per_pass", "train_subset_groups",
              "train_subset_seed", "heldout_groups"):
        assert P[k] == B.PREREG[k], k
    for lr in ("5e-5", "1e-4"):
        a = B.parse_args(_argv(**{"--lr": lr}))
        assert B.check_prereg(a) == (None, None, None, "FULL")
        assert (a.ipo_tau, a.ipo_anchor_lambda, a.ipo_coef_pass) == (0.05, 1.0, "fwd")
        assert B.lora_cfg(a) == ("wq_a,wq_b,wo_b", 16, 32.0) and B.model_sites(a) == MB_SITES
        ck = B._CkArgs(a)
        assert (ck.rank, ck.alpha, ck.objective) == (16, 32.0, "ipo_code")
    a = B.parse_args(_argv(**{"--ipo-tau": "0.05", "--ipo-anchor-lambda": "1.0", "--ipo-coef-pass": "grads"}))
    assert B.check_prereg(a)[3] == "FULL" and a.ipo_coef_pass == "grads"
    smoke = _argv(**{"--pair-heldout": None, "--pair-heldout-sha": None}) + ["--smoke", "--max-steps", "2"]
    assert B.check_prereg(B.parse_args(smoke))[3] == "SMOKE"
    fast = _argv() + ["--fast-rpp", "4", "--fast-prefetch", "4", "--fast-lazy-decode", "--fast-expert-f32",
                      "--fast-spec-batch", "--fast-compile", "--fast-expert-cache-gb", "24", "--lora-round", "sushi"]
    a = B.parse_args(fast)
    assert B.check_prereg(a)[3] == "FULL" and B.fast_config(a)["fast_rpp"] == 4  # objective-agnostic: accepted


@pytest.mark.parametrize("argv,match", [
    (_argv(**{"--variant": None}), "needs --variant"),
    (_argv(**{"--variant": "RT1-P"}), "needs --variant"),
    (_argv(**{"--lr": "3e-4"}), "--lr must be one of"),
    (_argv(**{"--lr": "2e-5"}), "--lr must be one of"),
    (_argv(**{"--ipo-tau": "0.1"}), "pre-registered 0.05"),
    (_argv(**{"--ipo-anchor-lambda": "0.5"}), "pre-registered 1.0"),
    (_argv() + ["--comp-wkv"], "comp_wkv"),
    (_argv() + ["--trim-tail"], "B20 speedups"),
    (_argv() + ["--stream"], "B20 speedups"),
    (_argv() + ["--offpath-reads"], "B20 speedups"),
    (_argv() + ["--pilot"], "no pilot"),
    (_argv(**{"--repair-heldout": "r", "--repair-heldout-sha": "s"}), "belong to --objective sft_full"),
    (_argv(**{"--pair-heldout": None, "--pair-heldout-sha": None}), "pre-registered for the full"),
    (_argv(**{"--pair-heldout-sha": None}), "go together"),
    (_argv(**{"--pair-heldout": None}) + ["--smoke"], "go together"),
    (_argv() + ["--max-steps", "3"], "smoke-only"),
    (_argv() + ["--smoke-groups", "3"], "smoke-only"),
])
def test_prereg_mb_refusals(argv, match):
    with pytest.raises(SystemExit, match=match):
        B.check_prereg(B.parse_args(argv))


def test_sft_objectives_refuse_the_ipo_flags_and_mb1():
    b20 = {"--objective": None, "--variant": None, "--pair-heldout": None, "--pair-heldout-sha": None, "--lr": "1e-4"}
    assert B.check_prereg(B.parse_args(_argv(**b20)))[3] == "FULL"
    rt = {"--objective": "sft_full", "--variant": "RT1-P", "--pair-heldout": None, "--pair-heldout-sha": None,
          "--repair-heldout": "r", "--repair-heldout-sha": "s"}
    assert B.check_prereg(B.parse_args(_argv(**rt)))[3] == "FULL"
    for extra in (["--pair-heldout", "x"], ["--ipo-tau", "0.05"], ["--ipo-anchor-lambda", "1.0"],
                  ["--ipo-coef-pass", "fwd"], ["--pair-heldout-sha", "s"]):
        for base in (b20, rt):
            with pytest.raises(SystemExit, match="ipo_code only"):
                B.check_prereg(B.parse_args(_argv(**base) + extra))
    with pytest.raises(SystemExit, match="variant in"):
        B.check_prereg(B.parse_args(_argv(**dict(rt, **{"--variant": "MB1"}))))
    # a stray --variant MB1 never changes a B20 run's adapter
    assert B.lora_cfg(B.parse_args(_argv(**dict(b20, **{"--variant": "MB1"})))) == (B.PREREG["sites"], 64, 128.0)


def test_mb_schedule():
    assert B.mb_schedule(32) == (8, (8,), 8)
    assert B.mb_schedule(33) == (9, (9,), 9)
    assert B.mb_schedule(800) == (200, (200,), 200)
    for g in (31, 801):
        with pytest.raises(SystemExit, match="outside the pre-registered"):
            B.mb_schedule(g)


# ------------------------------------------------------------------------------------------------ data
def _resp(base_tok, salt, eos):
    return [900, 901, 902] + [base_tok + 20 + ((j * (salt + 3)) % 97) for j in range(20)] + [950] + ([B.EOS] if eos else [])


def _ipo_rows(n_groups, negs, counter, task_prefix, prompt_len=8):
    """[(row, meta)] grouped: prompt shared by the group; pos ends in EOS, negatives do not (round-0 contract)."""
    out = []
    for k in range(n_groups):
        base_tok = 60000 + 200 * counter[0]
        counter[0] += 1
        prompt = list(range(base_tok, base_tok + prompt_len))
        kn = negs(k) if callable(negs) else negs
        for j in range(1 + kn):
            pos = j == 0
            r = {"input_ids": prompt + _resp(base_tok, j, pos), "loss_start": prompt_len}
            m = {"task": f"{task_prefix}{k}", "group": k, "role": "pos" if pos else "neg", "weight": 1.0 if pos else -1.0,
                 "tokens": len(r["input_ids"]) - prompt_len, "code_span": [3, 23]}
            if not pos:
                m["neg_class"] = "incorrect"
            out.append((r, m))
    return out


def _write(tmp, name, rows_meta, ents=None, entries=True):
    path = tmp / name
    path.write_text("".join(json.dumps(r) + "\n" for r, _ in rows_meta))
    Path(str(path) + ".meta.json").write_text(json.dumps([m for _, m in rows_meta]))
    idx = {}
    for i, (r, _) in enumerate(rows_meta):
        d = (ents or tmp / "entries") / f"{name}-{i}"
        if entries:
            if ents is not None:
                H._entry_dir(d, r["input_ids"], 20)
            idx[T.tokens_hex(r["input_ids"][:-1])] = d
    return path, idx


def test_ipo_loader_and_refusals(tmp_path):
    rm = _ipo_rows(4, lambda k: 1 + k % 3, [0], "t")
    path, idx = _write(tmp_path, "ok.rows.jsonl", rm)
    groups, sha, counts = B.load_ipo_groups(path, idx, 8192)
    assert [len(g) for g in groups] == [2, 3, 4, 2] and counts == {"negs_1": 2, "negs_2": 1, "negs_3": 1}
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest()
    p = groups[1][0]
    assert p["mask"].sum() == 20 and p["mask"][3:23].all() and p["mask_info"]["m_size"] == 3 * 20
    assert all(r["code_span"] == (3, 23) for g in groups for r in g)

    def refused(rows_meta, match, name):
        pth, ix = _write(tmp_path, name, rows_meta)
        with pytest.raises(SystemExit, match=match):
            B.load_ipo_groups(pth, ix, 8192)
    bad = [(r, dict(m)) for r, m in rm]
    del bad[0][1]["code_span"]  # positive without code_span
    refused(bad, "without a valid code_span", "a.rows.jsonl")
    bad = [(r, dict(m)) for r, m in rm]
    bad[0][1]["code_span"] = [3, 999]
    refused(bad, "code_span", "b.rows.jsonl")
    refused([x for x in rm if not (x[1]["group"] == 0 and x[1]["role"] == "neg")], "1-3 negs", "c.rows.jsonl")  # pos only
    bad = [(r, dict(m)) for r, m in rm]
    bad[1][1].update(role="pos", weight=1.0)  # two positives
    refused(bad, "1-3 negs", "d.rows.jsonl")
    bad = [(dict(r), dict(m)) for r, m in rm]
    bad[1][0]["input_ids"] = [7] + bad[1][0]["input_ids"][1:]  # the negative has another prompt
    refused(bad, "one prompt", "e.rows.jsonl")
    bad = [(r, dict(m)) for r, m in rm]
    bad[1][1]["task"] = "other"
    refused(bad, "mixes tasks", "f.rows.jsonl")
    bad = [(r, {k: v for k, v in m.items() if k != "group"}) for r, m in rm]
    refused(bad, "grouped format", "g.rows.jsonl")
    four = _ipo_rows(1, 4, [50], "q")  # 4 negatives
    refused(four, "1-3 negs", "h.rows.jsonl")
    pth, _ = _write(tmp_path, "i.rows.jsonl", rm)
    with pytest.raises(SystemExit, match="no prefix entry"):
        B.load_ipo_groups(pth, {}, 8192)


def _pho_rows(n_prompts, counter, solves=1, fails=2, task_prefix="dv"):
    out = []
    for k in range(n_prompts):
        base_tok = 90000 + 200 * counter[0]
        counter[0] += 1
        prompt = list(range(base_tok, base_tok + 8))
        for j in range(solves + fails):
            r = {"input_ids": prompt + _resp(base_tok, j, True), "loss_start": 8}
            out.append((r, {"task": f"{task_prefix}{k}", "group": f"p{k}", "role": "ho_solve" if j < solves else "ho_fail",
                            "code_span": [3, 23]}))
    return out


def test_pair_heldout_loader_and_refusals(tmp_path):
    rm = _pho_rows(4, [0])
    path, idx = _write(tmp_path, "pho.rows.jsonl", rm)
    groups, sha, counts = B.load_pair_heldout(path, idx, 8192)
    assert len(groups) == 4 and counts == {"ho_solve": 4, "ho_fail": 8} and all(len(g) == 3 for g in groups)
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest()

    def refused(rows_meta, match, name, ix=None):
        pth, i2 = _write(tmp_path, name, rows_meta)
        with pytest.raises(SystemExit, match=match):
            B.load_pair_heldout(pth, i2 if ix is None else ix, 8192)
    bad = [(r, dict(m)) for r, m in rm]
    bad[0][1]["role"] = "pos"
    refused(bad, "not in", "a.jsonl")
    refused([x for x in rm if not (x[1]["group"] == "p0" and x[1]["role"] == "ho_fail")], "needs >= 1 of each", "b.jsonl")
    bad = [(r, dict(m)) for r, m in rm]
    bad[2][1]["code_span"] = None
    refused(bad, "code_span", "c.jsonl")
    bad = [(dict(r), dict(m)) for r, m in rm]
    bad[1][0]["input_ids"] = [5] + bad[1][0]["input_ids"][1:]
    refused(bad, "one task / one prompt", "d.jsonl")
    refused(_pho_rows(2, [10]), "prompts < 3", "e.jsonl")
    refused(rm, "no prefix entry", "f.jsonl", ix={})


# ------------------------------------------------------------------------------------------------ the step
def _fake(layers=(21, 22)):
    FakeIPO.cots.clear()
    FakeIPO.batched_offset = FakeIPO.ref_offset = 0.0
    return FakeIPO("pack", layers=layers, boundary=20, frozen_spec_layers=(20,))


def _lora(m, seed=3, b_std=0.05):
    lora = T.init_lora(m.weights, m.layers, MB_SITES, 4, 1031)
    t = T.lora_to_tensors(lora)
    g = np.random.default_rng(seed)
    for k in t:
        if k.endswith("lora_b"):
            t[k] = (b_std * g.standard_normal(t[k].shape)).astype(np.float32)
    return T.tensors_to_lora(t, m.layers, MB_SITES)


def _chunk(tmp):
    rm = _ipo_rows(3, lambda k: k + 1, [0], "s")  # k = 1, 2, 3 negatives
    path, idx = _write(tmp, "s.rows.jsonl", rm)
    groups, _, _ = B.load_ipo_groups(path, idx, 8192)
    return groups


def _refs(m, chunk, lora, scale, deltas):
    """References that put each row's c at deltas[row i] (ref = logp - delta on the code span)."""
    ref = {}
    for g in chunk:
        for r in g:
            lp = m.logprob(r, lora, scale).astype(np.float64)
            a, b = r["code_span"]
            lp[a:b] -= deltas[r["i"]]
            ref[rid(r)] = lp.astype(np.float32)
    return ref


DELTAS = {0: -0.02, 1: -0.05,                       # group 0: c_p < 0 -> anchor ON
          2: 0.03, 3: 0.01, 4: 0.06,                 # group 1: anchor off, one pair already past tau's sign
          5: 0.08, 6: -0.01, 7: 0.02, 8: 0.09}       # group 2: 3 negatives


def _expected_cots(m, chunk, lora, scale, ref, tau=0.05, lam=1.0):
    c = {r["i"]: OB.code_c(m.logprob(r, lora, scale), ref[rid(r)], r["code_span"]) for g in chunk for r in g}
    out, anchors = {}, []
    for g in chunk:
        gt = OB.group_terms(c[g[0]["i"]], [c[n["i"]] for n in g[1:]], tau=tau, lam=lam)
        anchors.append(gt["anchor_on"])
        for r, d in zip(g, [gt["dL_dc_p"]] + gt["dL_dc_n"]):
            n = len(r["input_ids"]) - r["loss_start"]
            a, b = r["code_span"]
            cot = np.zeros(n, np.float32)
            cot[a:b] = np.float32(-d / (b - a))
            out[r["i"]] = cot
    return out, c, anchors


@pytest.mark.parametrize("rpp", [1, 2, 4])
def test_ipo_step_cotangents_equal_r0b_objective_and_r0_train_wiring(tmp_path, rpp):
    m = _fake()
    chunk = _chunk(tmp_path)
    lora, scale = _lora(m), 2.0
    ref = _refs(m, chunk, lora, scale, DELTAS)
    want, c_want, anchors = _expected_cots(m, chunk, lora, scale, ref)
    assert anchors == [True, False, False]  # both anchor branches are exercised
    hook = []
    acc, toks, info = B.ipo_step_grads(m, chunk, lora, scale, ref, rpp, 0.05, 1.0, "fwd",
                                       row_hook=lambda i, r, g, gi: hook.append((r["i"], gi["dL_dc"])))
    got = {i: cot for i, _, cot in FakeIPO.cots}
    assert sorted(got) == sorted(want) and all(np.array_equal(got[i], want[i]) for i in want)
    assert info["c"] == c_want and info["coupled"] == 9 and info["pairs"] == 6 and info["anchor_on"] == 1
    assert [i for i, _ in hook] == list(range(9))  # every row (both roles) forwarded, in row order
    # r0_train's own wiring (round 0b, design (a)) on the same fake: identical cotangents, grads, loss terms
    FakeIPO.cots.clear()
    a = SimpleNamespace(ipo_coef_pass="single", rows_per_pass=rpp, ipo_tau=0.05, ipo_anchor_lambda=1.0)
    acc0, toks0, info0, stop0 = B.R0.ipo_step_grads(m, chunk, lora, scale, ref, a, {})
    assert stop0 is None and toks0 == toks
    got0 = {i: cot for i, _, cot in FakeIPO.cots}
    assert all(np.array_equal(got0[i], want[i]) for i in want)
    assert set(acc0) == set(acc) and all(np.array_equal(acc0[k], acc[k]) for k in acc)
    for k in ("loss", "ipo", "anchor", "anchor_on", "pairs", "h_mean", "c_pos_mean", "c_neg_mean", "coupled"):
        assert info0[k] == info[k], k
    # the 'grads' coefficient pass gives the same step bit for bit
    acc2, _, info2 = B.ipo_step_grads(m, chunk, lora, scale, ref, rpp, 0.05, 1.0, "grads")
    assert all(np.array_equal(acc2[k], acc[k]) for k in acc) and info2["loss"] == info["loss"]


def test_ipo_step_fails_closed_on_coupling_and_provenance(tmp_path):
    m = _fake()
    chunk = _chunk(tmp_path)
    lora = _lora(m)
    ref = _refs(m, chunk, lora, 2.0, DELTAS)
    FakeIPO.batched_offset = 1e-3  # coefficient path != grad pass
    with pytest.raises(SystemExit, match="coupling mismatch"):
        B.ipo_step_grads(m, chunk, lora, 2.0, ref, 2, 0.05, 1.0, "fwd")
    FakeIPO.batched_offset = 0.0
    with pytest.raises(SystemExit, match="c_r != 0.0 at step 1"):  # first step with c != 0
        B.ipo_step_grads(m, chunk, lora, 2.0, ref, 2, 0.05, 1.0, "fwd", first_step=True)
    z = B.zero_b(lora)
    ref0 = {rid(r): m.logprob(r, z, 0.0) for g in chunk for r in g}
    acc, _, info = B.ipo_step_grads(m, chunk, z, 2.0, ref0, 2, 0.05, 1.0, "fwd", first_step=True)
    assert all(v == 0.0 for v in info["c"].values()) and info["anchor_on"] == 0
    # B = 0: dL/dc_p = sum_j 2/k (0 - tau) < 0 -> descent raises the positive, lowers the negatives
    g0 = {i: cot for i, _, cot in FakeIPO.cots[-9:]}
    assert all(g0[g[0]["i"]][5] > 0 for g in chunk) and all(g0[n["i"]][5] < 0 for g in chunk for n in g[1:])
    with pytest.raises(ValueError, match="coefficient pass"):
        B.ipo_coef_logps(m, chunk[0], lora, 2.0, "single")


# ------------------------------------------------------------------------------------------------ finite differences
def _loss_of_c(c_p, c_ns, tau=0.05, lam=1.0):
    return OB.group_terms(c_p, c_ns, tau=tau, lam=lam)["loss"]


@pytest.mark.parametrize("c_p,c_ns", [(-0.03, [0.01]), (0.04, [-0.02, 0.07]), (0.11, [0.02, -0.05, 0.09])])
def test_fd_dL_dc(c_p, c_ns):
    gt = OB.group_terms(c_p, c_ns)
    eps = 1e-6
    fd_p = (_loss_of_c(c_p + eps, c_ns) - _loss_of_c(c_p - eps, c_ns)) / (2 * eps)
    assert fd_p == pytest.approx(gt["dL_dc_p"], rel=1e-6, abs=1e-9)
    for j in range(len(c_ns)):
        up, dn = list(c_ns), list(c_ns)
        up[j] += eps
        dn[j] -= eps
        fd = (_loss_of_c(c_p, up) - _loss_of_c(c_p, dn)) / (2 * eps)
        assert fd == pytest.approx(gt["dL_dc_n"][j], rel=1e-6, abs=1e-9)


def test_fd_token_cotangent_is_dL_dNLL(tmp_path):
    """The step's per-token cotangent equals d L / d NLL_t: perturbing log pi_t by eps changes the summed group loss by
    -cot_t * eps (inside the code span) and by 0 outside it."""
    m = _fake()
    chunk = _chunk(tmp_path)
    lora, scale = _lora(m), 2.0
    ref = _refs(m, chunk, lora, scale, DELTAS)
    B.ipo_step_grads(m, chunk, lora, scale, ref, 2, 0.05, 1.0, "fwd")
    cots = {i: cot for i, _, cot in FakeIPO.cots}
    lp = {r["i"]: m.logprob(r, lora, scale).astype(np.float64) for g in chunk for r in g}
    rows = {r["i"]: r for g in chunk for r in g}

    def total(lps):
        L = 0.0
        for g in chunk:
            c = [OB.code_c(lps[r["i"]], ref[rid(r)].astype(np.float64), r["code_span"]) for r in g]
            L += _loss_of_c(c[0], c[1:])
        return L
    eps = 1e-5
    for i in (0, 1, 3, 8):
        for t in (0, 3, 10, 22, 23):  # 0 and 23 are outside the code span [3, 23)
            up = {k: v.copy() for k, v in lp.items()}
            dn = {k: v.copy() for k, v in lp.items()}
            up[i][t] += eps
            dn[i][t] -= eps
            fd = (total(up) - total(dn)) / (2 * eps)
            a, b = rows[i]["code_span"]
            if a <= t < b:
                assert fd == pytest.approx(-float(cots[i][t]), rel=1e-4, abs=1e-8), (i, t)
            else:
                assert fd == 0.0 and cots[i][t] == 0.0


def test_fd_adapter_gradient_through_the_fake(tmp_path):
    """End to end: the step's summed grads (cotangent through the fake's linear LoRA) == d(sum of group losses)/dB by
    central differences on single B entries."""
    m = _fake()
    chunk = _chunk(tmp_path)
    lora, scale = _lora(m), 2.0
    ref = _refs(m, chunk, lora, scale, DELTAS)
    acc, _, _ = B.ipo_step_grads(m, chunk, lora, scale, ref, 2, 0.05, 1.0, "fwd")
    base = T.lora_to_tensors(lora)

    def total(tensors):
        lo = T.tensors_to_lora(tensors, m.layers, MB_SITES)
        L = 0.0
        for g in chunk:
            c = [OB.code_c(m.logprob(r, lo, scale), ref[rid(r)], r["code_span"]) for r in g]
            L += _loss_of_c(c[0], c[1:])
        return L
    keys = sorted(k for k in base if k.endswith("lora_b"))
    checked = 0
    for k in keys[:4]:
        idx = np.unravel_index(int(np.argmax(np.abs(acc[k]))), acc[k].shape)
        eps = 2e-3
        up, dn = dict(base), dict(base)
        up[k] = base[k].copy()
        dn[k] = base[k].copy()
        up[k][idx] += eps
        dn[k][idx] -= eps
        fd = (total(up) - total(dn)) / (2 * eps)
        assert fd == pytest.approx(float(acc[k][idx]), rel=2e-2, abs=1e-6), k
        checked += 1
    assert checked == 4 and max(float(np.abs(acc[k]).max()) for k in keys) > 1e-4


# ------------------------------------------------------------------------------------------------ reads
def test_pair_read(tmp_path):
    rm = _pho_rows(5, [0])
    path, idx = _write(tmp_path, "pho.rows.jsonl", rm)
    groups, _, _ = B.load_pair_heldout(path, idx, 8192)
    rows = [r for g in groups for r in g]
    ref = {rid(r): -np.ones(len(r["input_ids"]) - r["loss_start"], np.float32) for r in rows}
    lps = {}
    for r in rows:
        lp = -np.ones(len(r["input_ids"]) - r["loss_start"], np.float32)
        a, b = r["code_span"]
        lp[a:b] += np.float32(0.1 if r["role"] == "ho_solve" else -0.05)
        lps[rid(r)] = lp
    rd = B.pair_read(groups, lps, ref, ("ho_solve", "ho_fail"))
    assert rd["prompts"] == 5 and len(rd["rows"]) == 15 and len(rd["per_prompt"]) == 5
    assert rd["c_win"] == pytest.approx(0.1, abs=1e-6) and rd["c_lose"] == pytest.approx(-0.05, abs=1e-6)
    assert rd["c_win_rows"] == pytest.approx(0.1, abs=1e-6) and rd["c_lose_rows"] == pytest.approx(-0.05, abs=1e-6)
    assert rd["contrast"] == pytest.approx(0.15, abs=1e-6) and rd["f_plus"] == 1.0
    assert rd["p_contrast"] == pytest.approx(1 / 32) and rd["p_win_up"] == pytest.approx(1 / 32)
    assert all(x["contrast"] == pytest.approx(0.15, abs=1e-6) for x in rd["per_prompt"])
    z = B.pair_read(groups, {k: v.copy() for k, v in ref.items()}, ref, ("ho_solve", "ho_fail"))
    assert z["contrast"] == 0.0 and all(x["c"] == 0.0 and x["c_full"] == 0.0 for x in z["rows"]) and z["p_contrast"] == 1.0
    with pytest.raises(ValueError, match="needs >= 1"):
        B.pair_read([groups[0][:1]], lps, ref, ("ho_solve", "ho_fail"))


# ------------------------------------------------------------------------------------------------ main() end to end
def _mb_setup(tmp, n_train=40, n_pho=4, pho_task_prefix="dv"):
    ents = tmp / "entries"
    counter = [0]
    ho, hmeta = H._groups_file(tmp, "round0.rows.jsonl", 40, "ho", counter, ents, 20, training=False)
    (tmp / "ho-groups.txt").write_text("".join(f"{m['group']}\t{m['task']}\n" for m in hmeta if m["role"] == "pos"))
    data, _ = _write(tmp, "mb.rows.jsonl", _ipo_rows(n_train, lambda k: 1 + (k % 3 == 0), [1000], "tr"), ents)
    pho, _ = _write(tmp, "mb-ho.rows.jsonl", _pho_rows(n_pho, [2000], task_prefix=pho_task_prefix), ents)
    (tmp / "bind.json").write_text(json.dumps([{"producer": "dsv41-cpu", "binding_sha256": "b" * 64}]))
    (tmp / "base.json").write_text(json.dumps({"base_identity": {"fake": True}}))
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    return ["--pack", str(tmp / "pack"), "--entries", str(ents), "--data", str(data), "--arm", "MB1-TEST",
            "--data-sha", sha(data), "--train-bindings", str(tmp / "bind.json"), "--heldout-data", str(ho),
            "--heldout-groups", str(tmp / "ho-groups.txt"), "--base-identity", str(tmp / "base.json"), "--lr", "1e-4",
            "--no-power-check", "--objective", "ipo_code", "--variant", "MB1", "--pair-heldout", str(pho),
            "--pair-heldout-sha", sha(pho)]


def _patch(mp):
    H._patch(mp)
    FakeIPO.cots.clear()
    FakeIPO.batched_offset = FakeIPO.ref_offset = 0.0
    mp.setattr(B.T, "Model", FakeIPO)


def _steps(out):
    return [{k: v for k, v in e.items() if k not in ("t", "t_step_s", "peak_gb", "bytes_read", "t_read")}
            for e in H._log(out) if e["event"] == "step"]


def test_main_mb1_full_end_to_end(tmp_path, monkeypatch):
    _patch(monkeypatch)
    out = tmp_path / "run"
    B.main(_mb_setup(tmp_path) + ["--out", str(out)])
    run = json.loads((out / "run.json").read_text())
    assert run["mode"] == "FULL" and run["steps_total"] == 10 and run["ckpt_steps"] == [10] and run["judged"] == 10
    assert run["prereg"]["objective"] == "ipo_code" and run["sites"] == list(MB_SITES)
    assert run["ipo"]["variant"] == "MB1" and (run["ipo"]["rank"], run["ipo"]["alpha"]) == (16, 32.0)
    assert (run["ipo"]["tau"], run["ipo"]["anchor_lambda"], run["ipo"]["coef_pass"]) == (0.05, 1.0, "fwd")
    assert run["ipo"]["pair_heldout"]["prompts"] == 4 and run["ipo"]["rows_forwarded_per_epoch"] == 94
    assert run["groups"] == 40 and run["rows"] == 94 and run["strata"] == {"negs_1": 26, "negs_2": 14}
    assert run["ref_reused"] == {"heldout": False, "train_subset": False, "pair_ho": False}
    assert run["init"]["rank"] == 16 and run["args"]["objective"] == "ipo_code"
    assert sorted(p.name for p in out.glob("heldout-step-*.json")) == ["heldout-step-000000.json", "heldout-step-000010.json"]
    assert sorted(p.name for p in (out / "ckpt").iterdir()) == ["step-000010"]
    steps = _steps(out)
    assert len(steps) == 10 and all(e["coupled_rows"] == e["rows"] for e in steps)
    assert sum(e["groups"] for e in steps) == 40 and sum(e["rows"] for e in steps) == 94  # one epoch, every row once
    assert steps[0]["c_pos_mean"] == 0.0 and steps[0]["c_neg_mean"] == 0.0 and steps[0]["term_anchor"] == 0.0
    assert steps[0]["loss"] == pytest.approx(0.05 ** 2) and all(np.isfinite(e["loss"]) for e in steps)
    assert len(FakeIPO.cots) == 94 and {r for _, r, _ in FakeIPO.cots} == {"pos", "neg"}  # negatives ARE forwarded
    assert len(list((out / "ref-train").glob("*.npy"))) == 94
    rd0 = json.loads((out / "heldout-step-000000.json").read_text())
    assert rd0["objective"] == "ipo_code" and rd0["pair_ho"]["contrast"] == 0.0 and rd0["train"]["pair"]["contrast"] == 0.0
    assert rd0["heldout"]["D"] == 0.0 and rd0["drift"] == 0.0 and rd0["train"]["pair"]["prompts"] == 32
    rd = json.loads((out / "heldout-step-000010.json").read_text())
    assert rd["pair_ho"]["prompts"] == 4 and rd["pair_ho"]["contrast"] != 0.0 and "p_contrast" in rd["pair_ho"]
    assert rd["train"]["pair"]["contrast"] != 0.0 and rd["train"]["pair"]["prompts"] == 32
    assert rd["train"]["masked_nll_drop"] != 0.0
    cfg = json.loads((out / "ckpt" / "step-000010" / "adapter" / "adapter_config.json").read_text())
    assert (cfg["rank"], cfg["alpha"]) == (16, 32.0) and cfg["training"]["objective"] == "ipo_code"
    st = json.loads((out / "ckpt" / "step-000010" / "state.json").read_text())
    assert st["variant"] == "MB1" and st["adam_t"] == 10
    t = T.load_tensors(out / "ckpt" / "step-000010" / "adapter" / "adapter.safetensors")
    assert len(t) == 19 * 3 * 2 and any(np.any(v) for k, v in t.items() if k.endswith("lora_b"))
    assert (out / "JUDGED").read_text().strip().endswith("step-000010") and (out / "FULL").exists()
    rec = [e for e in H._log(out) if e["event"] == "heldout_read"]
    assert [e["step"] for e in rec] == [0, 10] and rec[-1]["pair_ho"]["prompts"] == 4 and "rows" not in rec[-1]["pair_ho"]


def test_main_mb1_fast_flags_and_coef_pass_give_the_same_adapter(tmp_path, monkeypatch):
    outs = {}
    for name, extra in (("off", []), ("fast", ["--fast-rpp", "4", "--fast-prefetch", "4", "--fast-lazy-decode",
                                               "--fast-expert-f32", "--fast-spec-batch", "--fast-compile",
                                               "--fast-expert-cache-gb", "24"]),
                        ("grads", ["--ipo-coef-pass", "grads"])):
        _patch(monkeypatch)
        d = tmp_path / name
        d.mkdir()
        B.main(_mb_setup(d) + ["--out", str(d / "run")] + extra)
        outs[name] = d / "run"
    assert block.FAST == block.FAST_DEFAULTS
    ad = {k: T.load_tensors(o / "ckpt" / "step-000010" / "adapter" / "adapter.safetensors") for k, o in outs.items()}
    assert all(set(ad[k]) == set(ad["off"]) and all(np.array_equal(ad[k][x], ad["off"][x]) for x in ad["off"]) for k in ad)
    s = {k: [{x: v for x, v in e.items() if x not in ("t",)} for e in _steps(o)] for k, o in outs.items()}
    assert s["fast"] == s["off"] == s["grads"]
    assert json.loads((outs["fast"] / "run.json").read_text())["fast"]["fast_rpp"] == 4


def test_main_mb1_stops_on_reference_provenance_and_coupling(tmp_path, monkeypatch):
    _patch(monkeypatch)
    FakeIPO.ref_offset = 1e-3  # training references from a path that differs at scale 0 -> c != 0 at step 1
    with pytest.raises(SystemExit, match="c_r != 0.0 at step 1"):
        B.main(_mb_setup(tmp_path / "a") + ["--out", str(tmp_path / "a" / "run")])
    assert H._log(tmp_path / "a" / "run")[-1]["event"] == "stop"
    _patch(monkeypatch)
    FakeIPO.batched_offset = 1e-3  # coefficient pass differs from the grad pass
    with pytest.raises(SystemExit, match="coupling mismatch"):
        B.main(_mb_setup(tmp_path / "b") + ["--out", str(tmp_path / "b" / "run")])
    assert not (tmp_path / "b" / "run" / "ckpt").exists()


def test_main_mb1_data_refusals(tmp_path, monkeypatch):
    _patch(monkeypatch)
    with pytest.raises(SystemExit, match="outside the pre-registered"):
        B.main(_mb_setup(tmp_path / "a", n_train=20) + ["--out", str(tmp_path / "a" / "run")])
    _patch(monkeypatch)
    argv = _mb_setup(tmp_path / "b", pho_task_prefix="tr")  # pair held-out tasks == training tasks
    with pytest.raises(SystemExit, match="pair held-out tasks"):
        B.main(argv + ["--out", str(tmp_path / "b" / "run")])
    _patch(monkeypatch)
    argv = _mb_setup(tmp_path / "c")
    argv[argv.index("--pair-heldout-sha") + 1] = "0" * 64
    with pytest.raises(SystemExit, match="pre-registered"):
        B.main(argv + ["--out", str(tmp_path / "c" / "run")])
    # smoke: no --pair-heldout needed, any data size, read at the end only
    _patch(monkeypatch)
    argv = _mb_setup(tmp_path / "d", n_train=6)
    argv = argv[:argv.index("--pair-heldout")] + ["--smoke", "--max-steps", "2", "--smoke-heldout", "3"]
    B.main(argv + ["--out", str(tmp_path / "d" / "run")])
    run = json.loads((tmp_path / "d" / "run" / "run.json").read_text())
    assert run["mode"] == "SMOKE" and run["steps_total"] == 2 and run["ipo"]["pair_heldout"] is None
    assert (tmp_path / "d" / "run" / "heldout-step-000002.json").exists() and (tmp_path / "d" / "run" / "SMOKE").exists()


def test_main_mb1_resume_matches_uninterrupted_run(tmp_path, monkeypatch):
    _patch(monkeypatch)
    argv = _mb_setup(tmp_path)
    B.main(argv + ["--out", str(tmp_path / "full")])
    _patch(monkeypatch)
    calls = {"n": 0}

    def midrun(rec=None, stop_pct=15):
        calls["n"] += 1
        return "battery 14%" if calls["n"] == 6 else None
    monkeypatch.setattr(B.power, "midrun", midrun)
    monkeypatch.setattr(B.power, "recharge_pause", lambda log: 0.0)
    monkeypatch.setattr(B.power, "preflight", lambda: None)
    with pytest.raises(SystemExit, match="power stop"):
        B.main([x for x in argv if x != "--no-power-check"] + ["--out", str(tmp_path / "r")])
    B.main(argv + ["--out", str(tmp_path / "r2"), "--resume", str(tmp_path / "r" / "ckpt" / "step-000006"),
                   "--resume-run", str(tmp_path / "r")])
    fa = T.load_tensors(tmp_path / "full" / "ckpt" / "step-000010" / "adapter" / "adapter.safetensors")
    ra = T.load_tensors(tmp_path / "r2" / "ckpt" / "step-000010" / "adapter" / "adapter.safetensors")
    assert set(fa) == set(ra) and all(np.array_equal(fa[k], ra[k]) for k in fa)
    assert _steps(tmp_path / "r2") == _steps(tmp_path / "full")[6:]


# ------------------------------------------------------------------------------------------------ wall-time options
def _passes(out):
    return [e["pass"] for e in H._log(out) if e["event"] == "read_pass"]


def test_main_mb1_step0_from_refs_equals_the_full_step0_read(tmp_path, monkeypatch):
    _patch(monkeypatch)
    argv = _mb_setup(tmp_path)
    B.main(argv + ["--out", str(tmp_path / "refs")])
    _patch(monkeypatch)
    B.main(argv + ["--out", str(tmp_path / "full"), "--full-step0-read"])
    p = _passes(tmp_path / "refs")
    assert p[:3] == ["ref:heldout", "ref:train_subset", "ref:pair_ho"] and p[3] == "step0_check"
    assert not [x for x in p if x.endswith(":0")] and {"heldout:10", "train_subset:10", "pair_ho:10"} <= set(p)
    assert {"heldout:0", "train_subset:0", "pair_ho:0"} <= set(_passes(tmp_path / "full"))
    chk = [e for e in H._log(tmp_path / "refs") if e["event"] == "step0_check"][0]
    assert chk["bitwise"] and chk["max_abs_diff"] == 0.0 and len(chk["rows"]) == 2
    r0a = json.loads((tmp_path / "refs" / "heldout-step-000000.json").read_text())
    r0b = json.loads((tmp_path / "full" / "heldout-step-000000.json").read_text())
    assert r0a.pop("step0")["source"].startswith("references") and "step0" not in r0b
    assert r0a == r0b  # the step-0 read computed from the references IS the full step-0 read
    run = json.loads((tmp_path / "refs" / "run.json").read_text())
    assert run["ipo"]["step0"] == "from refs" and run["ipo"]["r0_heldout_read"] == "end"
    fa, fb = (T.load_tensors(tmp_path / d / "ckpt" / "step-000010" / "adapter" / "adapter.safetensors") for d in ("refs", "full"))
    assert all(np.array_equal(fa[k], fb[k]) for k in fa)
    rd = json.loads((tmp_path / "refs" / "heldout-step-000010.json").read_text())
    assert rd["r0_heldout"] and "drift" in rd and isinstance(rd["pair_ho"]["displacement_ok"], bool)


def test_main_mb1_step0_check_fails_closed(tmp_path, monkeypatch):
    _patch(monkeypatch)
    real = FakeIPO.logprob

    def lp(self, row, lora, scale):  # at B = 0 the run scale reads differently from scale 0 (not the base)
        return (real(self, row, lora, scale) + np.float32(1e-3 if scale else 0.0)).astype(np.float32)
    monkeypatch.setattr(FakeIPO, "logprob", lp)
    with pytest.raises(SystemExit, match="step-0 check"):
        B.main(_mb_setup(tmp_path) + ["--out", str(tmp_path / "run")])
    assert not (tmp_path / "run" / "heldout-step-000000.json").exists()


def test_main_mb1_r0_heldout_off(tmp_path, monkeypatch):
    _patch(monkeypatch)
    out = tmp_path / "run"
    B.main(_mb_setup(tmp_path) + ["--out", str(out), "--r0-heldout-read", "off"])
    assert not [x for x in _passes(out) if "heldout:" in x and "pair" not in x]
    run = json.loads((out / "run.json").read_text())
    assert run["ref_reused"] == {"train_subset": False, "pair_ho": False} and run["ipo"]["r0_heldout_read"] == "off"
    rd = json.loads((out / "heldout-step-000010.json").read_text())
    assert not rd["r0_heldout"] and "heldout" not in rd and "drift" not in rd and rd["pair_ho"]["prompts"] == 4
    with pytest.raises(SystemExit, match="--ref-from excludes"):
        B.check_prereg(B.parse_args(_argv(**{"--ref-from": "x", "--r0-heldout-read": "off"})))
    with pytest.raises(SystemExit, match="--ref-from excludes"):
        B.check_prereg(B.parse_args(_argv(**{"--ref-from": "x", "--ref-dir": "y"})))
    for extra in (["--ref-from", "x"], ["--r0-heldout-read", "end"], ["--full-step0-read"]):
        with pytest.raises(SystemExit, match="ipo_code only"):
            B.check_prereg(B.parse_args(_argv(**{"--objective": None, "--variant": None, "--pair-heldout": None,
                                                 "--pair-heldout-sha": None, "--lr": "1e-4"}) + extra))


def test_main_mb1_ref_from_an_rt_run(tmp_path, monkeypatch):
    """The RT1-P case: an sft_full run's round-0 held-out references (same rows, groups, pack, chip, base identity,
    entry bytes) are reused by MB1 after the provenance checks and a 2-row bitwise spot check; tampering refuses."""
    import shutil

    import test_rt_sft_full as RTT
    pack = str(tmp_path / "pack")
    H._patch(monkeypatch)
    (tmp_path / "rt").mkdir()
    rargv = RTT._rt_setup(tmp_path / "rt")
    rargv[rargv.index("--pack") + 1] = pack
    B.main(rargv + ["--out", str(tmp_path / "rt" / "run"), "--smoke", "--max-steps", "1"])
    src = tmp_path / "rt" / "run"
    assert (src / "ckpt" / "step-000001" / "adapter" / "adapter_config.json").exists()
    (tmp_path / "mb").mkdir()
    argv = _mb_setup(tmp_path / "mb")
    argv[argv.index("--pack") + 1] = pack
    _patch(monkeypatch)
    out = tmp_path / "mb" / "run"
    B.main(argv + ["--out", str(out), "--ref-from", str(src)])
    run = json.loads((out / "run.json").read_text())
    assert run["ref_reused"] == {"heldout": True, "train_subset": False, "pair_ho": False}
    ev = [e for e in H._log(out) if e["event"] == "ref_from"][0]
    assert ev["spot_bitwise"] and len(ev["spot_rows"]) == 2 and run["ipo"]["ref_from"]["run"] == str(src)
    assert "ref:heldout" not in _passes(out) and "ref_from_spot" in _passes(out)
    # a different pack path / base identity / tampered reference: refused
    for name, edit in (("pack", lambda d: _edit_run(d, ["args", "pack"], "/elsewhere")),
                       ("base", lambda d: _edit_cfgs(d)),
                       ("spot", lambda d: _tamper_ref(d))):
        bad = tmp_path / f"src-{name}"
        shutil.copytree(src, bad)
        edit(bad)
        _patch(monkeypatch)
        with pytest.raises(SystemExit, match="not the same held-out reference setup" if name != "spot" else "differ bitwise"):
            B.main(argv + ["--out", str(tmp_path / "mb" / f"run-{name}"), "--ref-from", str(bad)])


def _edit_run(d, keys, v):
    run = json.loads((d / "run.json").read_text())
    run[keys[0]][keys[1]] = v
    (d / "run.json").write_text(json.dumps(run))


def _edit_cfgs(d):
    for c in d.glob("ckpt/step-*/adapter/adapter_config.json"):
        cfg = json.loads(c.read_text())
        cfg["base_identity"] = {"other": True}
        c.write_text(json.dumps(cfg))


def _tamper_ref(d):
    """One ulp off on every reference of the held-out list (sidecars untouched: they still pass reference_cache)."""
    run = json.loads((d / "run.json").read_text())
    by = {}
    for f in (d / "ref").glob("*.json"):
        by.setdefault(json.loads(f.read_text())["list_sha256"], []).append(f)
    hl = [fs for fs in by.values() if len(fs) == run["heldout"]["rows"]]
    assert len(hl) == 1
    for f in hl[0]:
        arr = np.load(f.with_suffix(".npy"))
        arr[0] = np.nextafter(arr[0], np.float32(0))
        np.save(f.with_suffix(".npy"), arr)
