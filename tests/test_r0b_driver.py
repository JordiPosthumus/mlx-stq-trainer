"""Round 0b through tools/r0_train.main() (PLAN_ROUND0B_v2 6.2; the real driver, not only the step function), on the
linear fake model of test_r0_gaw (log pi_rt = base_rt + scale * sum_k <F_rtk, B_k>, ref = base):
 #1  trajectory == an independent numpy reference of the coupled IPO step (unequal lengths, k in {1,2,3}, both classes,
     a NONZERO init so c != 0 and the anchor kink is avoided; NS3)
 #2  finite differences of the written loss through the coupled path (ipo_step_grads) <= 1e-3, planted defects red:
     wrong partner c, global sign flip, anchor sign flip; a stale coefficient trips the runtime coupling check
 #3  the runtime coupling check: a coefficient-pass forward that differs by one ulp -> infrastructure stop
 #6  judged = end of epoch 2; the epoch-1 checkpoint is measured, never judged / exported; an epoch-2 guard trip judges
     nothing; the eval schedule is 0 / mid / end per epoch
 #9  --round0b fail-closed refusals for every asserted value; mutual exclusion with --round0
 #10 step-1 sanity: c_r == 0.0 for every step-1 row (B = 0, reused refs), else an infrastructure stop
 plus --mlx-cache-limit-gb (set before the first allocation, logged). CPU, seconds."""
import hashlib
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

import test_r0_flags as F
import test_r0_gaw as G
from exl3_mlx import stqtrain as T

R0 = G.R0
OB = R0.OB


def _patch(mp):
    mp.setattr(T, "Model", G.FakeModel)
    mp.setattr(R0, "require_tier_a", lambda: {"fake": True})
    mp.setattr(R0.benchlib, "environment", lambda tree: {})


def _nonzero_init(tmp, seed=1031, rank=G.RANK, sd=0.3):
    fm = G.FakeModel("x")
    lora = T.init_lora(fm.weights, G.LAYERS, G.SITES, rank, seed)
    t = T.lora_to_tensors(lora)
    g = np.random.default_rng(5)
    t = {k: (g.normal(0, sd, v.shape).astype(np.float32) if k.endswith("lora_b") else v) for k, v in t.items()}
    p = tmp / "init.safetensors"
    sha = T.save_tensors(t, p)
    Path(str(p) + ".json").write_text(json.dumps({"seed": seed, "rank": rank, "sites": list(G.SITES), "sha256": sha}))
    return p


def _argv(tmp, extra=(), gps=2, epochs=2, lr="1e-2", out="run"):
    return ["r0_train.py", "--pack", "x", "--entries", str(tmp / "entries"), "--data", str(tmp / "train.rows.jsonl"),
            "--val", str(tmp / "val.rows.jsonl"), "--summary", str(tmp / "summary.json"), "--base-identity",
            str(tmp / "bi.json"), "--out", str(tmp / out), "--sites", ",".join(G.SITES), "--rank", str(G.RANK),
            "--alpha", str(2 * G.RANK), "--groups-per-step", str(gps), "--max-epochs", str(epochs), "--lr", lr,
            "--producer", "dsv41-cpu", "--objective", "ipo_code", "--displacement-every", "0", *extra]


def _main(mp, argv, patch=None):
    _patch(mp)
    if patch:
        patch(mp)
    mp.setattr(R0.sys, "argv", argv)
    R0.main()


def _log(out):
    return [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()]


# --------------------------------------------------------------------------------------------- #1 numpy reference
def _ipo_reference(rows, meta, init, steps, gps, lr, scale, tau=0.05, lam=1.0):
    """Independent numpy trajectory: c_r = scale * mean_{C_r} sum_k <F_rk, B_k> (ref = base), the written group loss,
    dL/dB_k = sum_r dL/dc_r * scale * mean_{C_r} F_rk, left fold over rows, / groups, spec clip 1.0, fp32 Adam."""
    P = {k: v.copy() for k, v in T.load_tensors(init).items()}
    keys = sorted(P)
    shapes = {k: P[k].shape for k in keys}
    rr = [{"i": i, "input_ids": r["input_ids"], "loss_start": r["loss_start"], "group": m["group"], "role": m["role"],
           "span": (m["code_span"][0], m["code_span"][1])} for i, (r, m) in enumerate(zip(rows, meta))]
    feats = {r["i"]: G.FakeModel.feats(r, keys, shapes)[1] for r in rr}
    groups = []
    for r in rr:
        if not groups or groups[-1][0]["group"] != r["group"]:
            groups.append([r])
        else:
            groups[-1].append(r)
    order = []
    while len(order) < steps:
        order += [groups[s:s + gps] for s in range(0, len(groups), gps)]
    m_, v_, t = {k: np.zeros_like(P[k]) for k in keys}, {k: np.zeros_like(P[k]) for k in keys}, 0
    lk = G.lin(keys)
    for chunk in order[:steps]:
        def cval(r):
            a, b = r["span"]
            lin_ = sum(np.tensordot(feats[r["i"]][k], P[k], axes=P[k].ndim) for k in lk).astype(np.float32)
            d = (np.float32(scale) * lin_).astype(np.float32).astype(np.float64)  # logp - ref (ref = base exactly)
            return float(d[a:b].mean())
        dl = {}
        for g in chunk:
            p, ns = g[0], g[1:]
            cp, k = cval(p), len(ns)
            hs = [cp - cval(n) for n in ns]
            dl[p["i"]] = sum(2 * (h - tau) / k for h in hs) - (lam if cp < 0 else 0.0)
            for n, h in zip(ns, hs):
                dl[n["i"]] = -2 * (h - tau) / k
        acc = None
        for r in [x for g in chunk for x in g]:
            a, b = r["span"]
            cot = np.zeros(len(r["input_ids"]) - r["loss_start"], np.float32)
            cot[a:b] = np.float32(-dl[r["i"]] / (b - a))
            g_ = {k: (-np.float32(scale) * np.tensordot(cot, feats[r["i"]][k], axes=1)).astype(np.float32) if k in lk
                  else np.zeros(shapes[k], np.float32) for k in keys}
            acc = g_ if acc is None else {k: (acc[k] + g_[k]).astype(np.float32) for k in keys}
        gg = {k: (acc[k] / np.float32(len(chunk))).astype(np.float32) for k in keys}
        tot = math.sqrt(sum(float(np.sum(gg[k] * gg[k], dtype=np.float32)) for k in keys))
        sc = min(1.0 / (tot + 1e-6), 1.0)
        if sc < 1:
            gg = {k: (gg[k] * np.float32(sc)).astype(np.float32) for k in keys}
        t += 1
        c1 = np.float32(lr) / (np.float32(1) - np.float32(0.9) ** np.float32(t))
        c2 = np.float32(1) / np.sqrt(np.float32(1) - np.float32(0.999) ** np.float32(t))
        for k in keys:
            m_[k] = (m_[k] * np.float32(0.9) + np.float32(0.1) * gg[k]).astype(np.float32)
            v_[k] = (v_[k] * np.float32(0.999) + np.float32(1 - 0.999) * gg[k] * gg[k]).astype(np.float32)
            P[k] = (P[k] - (c1 * m_[k]) / (np.sqrt(v_[k]) * c2 + np.float32(1e-8))).astype(np.float32)
    return P


def test_trajectory_matches_numpy_reference(tmp_path, monkeypatch):
    rows, meta = F._write_rows(tmp_path, n_groups=6, negs=(1, 2, 3), pos_spans=True)
    init = _nonzero_init(tmp_path)
    steps = 4
    _main(monkeypatch, _argv(tmp_path, ["--init", str(init), "--max-steps", str(steps), "--eval-every", "100"], gps=2,
                             epochs=2, lr="1e-2"))
    got = T.load_tensors(tmp_path / "run" / "ckpt" / f"step-{steps:06d}" / "adapter" / "adapter.safetensors")
    ref = _ipo_reference(rows, meta, init, steps, 2, 1e-2, 2.0)
    assert G._close(got, ref), "trainer != independent numpy IPO trajectory"
    st = [e for e in _log(tmp_path / "run") if e["event"] == "step"]
    # every row of every step passed the runtime coupling check (2 groups/step; rows = pairs + groups)
    assert all(e["coupled_rows"] == e["pairs"] + 2 for e in st)
    assert st[0]["pairs"] > 0 and "update_over_lr" in st[0]


# --------------------------------------------------------------------------------------------- #2 FD through coupling
class _A:
    ipo_tau, ipo_anchor_lambda, rows_per_pass = 0.05, 1.0, 2


def _fixture_rows(tmp):
    rows, meta = F._write_rows(tmp, n_groups=3, negs=(1, 2, 3), pos_spans=True)
    out = []
    for i, (r, m) in enumerate(zip(rows, meta)):
        out.append({"i": i, "input_ids": r["input_ids"], "loss_start": r["loss_start"], "role": m["role"],
                    "task": m["task"], "group": m["group"], "neg_class": m["neg_class"], "entry": f"e{i}",
                    "code_span": tuple(m["code_span"])})
    groups = []
    for r in out:
        if not groups or groups[-1][0]["group"] != r["group"]:
            groups.append([r])
        else:
            groups[-1].append(r)
    return groups


def _total_loss(fm, groups, lora, scale, ref, lam=1.0):
    tot = 0.0
    for g in groups:
        cs = [OB.code_c(fm.logprob(r, lora, scale), ref[R0.row_id(r)], r["code_span"]) for r in g]
        tot += sum(((cs[0] - c) - 0.05) ** 2 for c in cs[1:]) / (len(g) - 1) + lam * max(0.0, -cs[0])
    return tot


def _setup_fd(tmp):
    groups = _fixture_rows(tmp)
    fm = G.FakeModel("x")
    lora = T.tensors_to_lora(T.load_tensors(_nonzero_init(tmp)), G.LAYERS, G.SITES)
    ref = {R0.row_id(r): fm.logprob(r, lora, 0.0) for g in groups for r in g}
    return groups, fm, lora, ref


def _fd_check(groups, fm, lora, ref, grads, n_dirs=6, seed=0):
    P = T.lora_to_tensors(lora)
    keys = [k for k in sorted(P) if k.endswith("lora_b")]
    g = np.random.default_rng(seed)
    errs = []
    for _ in range(n_dirs):
        d = {k: g.standard_normal(P[k].shape).astype(np.float32) for k in keys}
        an = sum(float(np.sum(grads[k].astype(np.float64) * d[k])) for k in keys)
        e = 1e-3
        up = T.tensors_to_lora({k: (P[k] + e * d[k] if k in d else P[k]) for k in P}, G.LAYERS, G.SITES)
        dn = T.tensors_to_lora({k: (P[k] - e * d[k] if k in d else P[k]) for k in P}, G.LAYERS, G.SITES)
        fd = (_total_loss(fm, groups, up, 2.0, ref) - _total_loss(fm, groups, dn, 2.0, ref)) / (2 * e)
        errs.append(abs(an - fd) / max(abs(fd), 1e-3))
    return max(errs)


def test_fd_through_the_coupled_path(tmp_path):
    groups, fm, lora, ref = _setup_fd(tmp_path)
    cs = [OB.code_c(fm.logprob(g[0], lora, 2.0), ref[R0.row_id(g[0])], g[0]["code_span"]) for g in groups]
    assert min(abs(c) for c in cs) > 1e-3, "FD fixture must keep |c_p| away from the anchor kink"
    acc, toks, info, stop = R0.ipo_step_grads(fm, groups, lora, 2.0, ref, _A(), {})
    assert stop is None and info["coupled"] == sum(len(g) for g in groups)
    assert _fd_check(groups, fm, lora, ref, acc) <= 1e-3


@pytest.mark.parametrize("defect", ["wrong_partner", "global_sign", "anchor_sign"])
def test_fd_planted_defects_go_red(tmp_path, monkeypatch, defect):
    groups, fm, lora, ref = _setup_fd(tmp_path)
    orig = OB.group_terms
    if defect == "wrong_partner":  # each group's negatives paired with the NEXT group's positive c
        state = {"prev": None}

        def gt(c_p, c_ns, tau=0.05, lam=1.0):
            use = state["prev"] if state["prev"] is not None else c_p
            state["prev"] = c_p
            return orig(use, c_ns, tau, lam)
        monkeypatch.setattr(OB, "group_terms", gt)
    elif defect == "global_sign":
        def gt(c_p, c_ns, tau=0.05, lam=1.0):
            r = orig(c_p, c_ns, tau, lam)
            return dict(r, dL_dc_p=-r["dL_dc_p"], dL_dc_n=[-x for x in r["dL_dc_n"]])
        monkeypatch.setattr(OB, "group_terms", gt)
    else:  # anchor sign flip, on a fixture where the anchor is active
        def gt(c_p, c_ns, tau=0.05, lam=1.0):
            return orig(c_p, c_ns, tau, -lam if c_p < 0 else lam) | {"anchor_on": c_p < 0}
        monkeypatch.setattr(OB, "group_terms", gt)
        P = T.lora_to_tensors(lora)  # push every positive's c below 0 so the anchor engages
        cs0 = [OB.code_c(fm.logprob(g[0], lora, 2.0), ref[R0.row_id(g[0])], g[0]["code_span"]) for g in groups]
        if not any(c < 0 for c in cs0):
            lora = T.tensors_to_lora({k: (-v if k.endswith("lora_b") else v) for k, v in P.items()}, G.LAYERS, G.SITES)
        cs = [OB.code_c(fm.logprob(g[0], lora, 2.0), ref[R0.row_id(g[0])], g[0]["code_span"]) for g in groups]
        assert any(c < -1e-3 for c in cs)
    acc, _, _, stop = R0.ipo_step_grads(fm, groups, lora, 2.0, ref, _A(), {})
    assert stop is None
    assert _fd_check(groups, fm, lora, ref, acc) > 1e-2, f"planted defect {defect} was not caught"


def test_stale_coefficient_trips_the_coupling_check(tmp_path, monkeypatch):
    """A coefficient taken from a different (stale) forward than the grad pass: caught by the runtime check."""
    groups, fm, lora, ref = _setup_fd(tmp_path)
    P = T.lora_to_tensors(lora)
    stale = T.tensors_to_lora({k: (v * np.float32(0.9) if k.endswith("lora_b") else v) for k, v in P.items()},
                              G.LAYERS, G.SITES)
    orig = G.FakeModel.logprob
    monkeypatch.setattr(G.FakeModel, "logprob", lambda self, r, lo, sc: orig(self, r, stale, sc))
    _, _, _, stop = R0.ipo_step_grads(fm, groups, lora, 2.0, ref, _A(), {})
    assert stop and stop.startswith("infra: coupling mismatch")


# --------------------------------------------------------------------------------------------- #3 runtime coupling
def test_one_ulp_coefficient_difference_is_an_infra_stop(tmp_path, monkeypatch):
    F._write_rows(tmp_path, n_groups=4, pos_spans=True)
    init = _nonzero_init(tmp_path)
    orig = G.FakeModel.logprob
    calls = {"n": 0}

    def lp(self, r, lo, sc):
        x = orig(self, r, lo, sc)
        calls["n"] += 1
        if sc != 0.0 and calls["n"] > 30:  # past the refs + step-0 eval: perturb one coefficient-pass value by 1 ulp
            x = x.copy()
            x[r["code_span"][0]] = np.nextafter(x[r["code_span"][0]], np.float32(0))
        return x
    with pytest.raises(SystemExit) as e:
        _main(monkeypatch, _argv(tmp_path, ["--init", str(init)]), patch=lambda mp: mp.setattr(G.FakeModel, "logprob", lp))
    assert "infra: coupling mismatch" in str(e.value)
    out = tmp_path / "run"
    assert (out / "INFRA_STOP.json").exists() and not (out / "ABORTED").exists()
    assert not (out / "JUDGED").exists() and not (out / "export").exists()


# --------------------------------------------------------------------------------------------- #6 judged epoch
def test_judged_is_end_of_epoch_2_and_epoch_1_is_measured_only(tmp_path, monkeypatch):
    F._write_rows(tmp_path, n_groups=8, negs=(1, 2, 3), pos_spans=True)
    _main(monkeypatch, _argv(tmp_path, ["--judged-epoch", "2"], gps=2, epochs=2))
    out = tmp_path / "run"
    log = _log(out)
    evals = [e["step"] for e in log if e["event"] == "eval"]
    assert evals == [0, 2, 4, 6, 8]  # 0 / mid / end of epoch 1 / mid / end of epoch 2 (4 steps per epoch)
    dl = [e for e in log if e["event"] == "delivery"]
    assert [(e["step"], e["judged"]) for e in dl] == [(4, False), (8, True)]
    assert (out / "delivery-step000004.json").exists() and (out / "delivery-step000008.json").exists()
    assert json.loads((out / "delivery.json").read_text())["step"] == 8
    assert (out / "JUDGED").read_text().strip().endswith("step-000008")
    judged_evals = [e["step"] for e in log if e["event"] == "eval" and e.get("judged")]
    assert judged_evals == [8]
    for e in log:
        if e["event"] == "eval" and e["step"] > 0:
            assert e["code_val"]["twinfree"] is None and e["code_val"]["all"]["tasks"] > 0  # D_val at every full eval


def test_epoch_2_guard_trip_judges_nothing(tmp_path, monkeypatch):
    """A displacement trip at the epoch-2 mid eval (step 6 of 8): nothing judged or exported, ABORTED; the epoch-1
    checkpoint (step 4) was measured but never becomes the judged one."""
    F._write_rows(tmp_path, n_groups=8, negs=(1, 2, 3), pos_spans=True)
    steps = {"n": 0}
    orig_adam, orig_stop = T.clip_and_adam, R0.displacement_stop

    def adam(*a, **k):
        steps["n"] += 1
        return orig_adam(*a, **k)

    def trip(vp, vg, p0, p0g):
        return "displacement: planted (epoch 2)" if steps["n"] >= 5 else orig_stop(vp, vg, p0, p0g)

    def patch(mp):
        mp.setattr(T, "clip_and_adam", adam)
        mp.setattr(R0, "displacement_stop", trip)
    with pytest.raises(SystemExit) as e:
        _main(monkeypatch, _argv(tmp_path, ["--judged-epoch", "2"], gps=2, epochs=2), patch=patch)
    assert "displacement" in str(e.value)
    out = tmp_path / "run"
    assert (out / "ABORTED").exists() and not (out / "JUDGED").exists() and not (out / "export").exists()
    assert (out / "delivery-step000004.json").exists()  # epoch 1 was measured
    assert not (out / "delivery.json").exists()
    assert json.loads((out / "delivery-step000004.json").read_text())["judged"] is False


# --------------------------------------------------------------------------------------------- #10 step-1 sanity
def test_step1_rows_must_have_zero_contrast(tmp_path, monkeypatch):
    """With B = 0 (fresh init) every step-1 c_r is exactly 0.0; a reference that differs by one ulp -> infra stop."""
    F._write_rows(tmp_path, n_groups=4, pos_spans=True)
    _main(monkeypatch, _argv(tmp_path, out="ok"))  # fresh init: passes
    assert (tmp_path / "ok" / "JUDGED").exists()

    orig = R0.reference_cache

    def bad_ref(model, rows, lora, out, ref_dir=None, chip=None):
        ref = orig(model, rows, lora, out, ref_dir, chip)
        k = R0.row_id(rows[0])
        ref[k] = ref[k].copy()
        ref[k][rows[0]["code_span"][0]] = np.nextafter(ref[k][rows[0]["code_span"][0]], np.float32(0))
        return ref
    with pytest.raises(SystemExit) as e:
        _main(monkeypatch, _argv(tmp_path, out="bad"), patch=lambda mp: mp.setattr(R0, "reference_cache", bad_ref))
    assert "infra: reference provenance" in str(e.value)
    assert (tmp_path / "bad" / "INFRA_STOP.json").exists() and not (tmp_path / "bad" / "JUDGED").exists()


# --------------------------------------------------------------------------------------------- cache limit
def test_mlx_cache_limit_set_before_allocation_and_logged(tmp_path, monkeypatch):
    F._write_rows(tmp_path, n_groups=4, pos_spans=True)
    order = []
    orig_set, orig_tier = mx.set_cache_limit, R0.require_tier_a

    def setc(n):
        order.append(("set", n))
        return orig_set(n)

    def patch(mp):
        mp.setattr(R0.mx, "set_cache_limit", setc)
        mp.setattr(R0, "require_tier_a", lambda: order.append(("tier", None)) or {"fake": True})
    try:
        _main(monkeypatch, _argv(tmp_path, ["--mlx-cache-limit-gb", "3"]), patch=patch)
    finally:
        orig_set(orig_set(0))  # restore whatever limit was in force before
    assert order[0] == ("set", 3 << 30) and order[1][0] == "tier"
    run = json.loads((tmp_path / "run" / "run.json").read_text())
    assert run["mlx_cache_limit"]["limit_bytes"] == 3 << 30


# --------------------------------------------------------------------------------------------- #9 --round0b preset
def _r0b_fixture(tmp):
    """Round-0-named rows with code spans, a guard file and an init; the preset's pinned shas are patched to the
    fixture's own (computed here), so a correct invocation passes and each mutation is refused."""
    F._write_rows(tmp, n_groups=8, negs=(1, 2, 3), pos_spans=True)
    for name in ("train", "val"):
        src = tmp / f"{name}.rows.jsonl"
        dst = tmp / ("round0.rows.jsonl" if name == "train" else "round0-val.rows.jsonl")
        dst.write_text(src.read_text())
        Path(str(dst) + ".meta.json").write_text(Path(str(src) + ".meta.json").read_text())
    (tmp / "summary.json").write_text(json.dumps({"sha256": hashlib.sha256((tmp / "round0.rows.jsonl").read_bytes())
                                                  .hexdigest()}))
    (tmp / "guard.txt").write_text("t0\nt1\n")
    init = _nonzero_init(tmp, sd=0.0)  # B = 0 so the step-1 sanity holds
    groups_n = 8
    perm = np.random.default_rng(1031).permutation(groups_n)
    shas = {"init": T.file_sha256(init), "perm": hashlib.sha256(perm.astype("<i8").tobytes()).hexdigest(),
            "val_guard": T.file_sha256(tmp / "guard.txt")}
    vb = json.loads(next((tmp / "entries").iterdir()).joinpath("entry.json").read_text())["binding_sha256"]
    argv = ["r0_train.py", "--pack", "x", "--entries", str(tmp / "entries"), "--data", str(tmp / "round0.rows.jsonl"),
            "--val", str(tmp / "round0-val.rows.jsonl"), "--summary", str(tmp / "summary.json"), "--base-identity",
            str(tmp / "bi.json"), "--out", str(tmp / "r"), "--sites", ",".join(G.SITES), "--rank", str(G.RANK),
            "--producer", "dsv41-cpu", "--val-binding", vb, "--round0b", "--objective", "ipo_code", "--max-epochs", "2",
            "--rows-per-pass", "2", "--init", str(init), "--val-guard-tasks", str(tmp / "guard.txt")]
    return argv, shas


def test_round0b_valid_run(tmp_path, monkeypatch):
    argv, shas = _r0b_fixture(tmp_path)
    _main(monkeypatch, argv, patch=lambda mp: mp.setattr(R0, "ROUND0B_SHA", shas))
    run = json.loads((tmp_path / "r" / "run.json").read_text())
    a = run["args"]
    assert (a["objective"], a["ipo_tau"], a["ipo_anchor_lambda"], a["lr"], a["groups_per_step"], a["max_epochs"],
            a["judged_epoch"], a["rows_per_pass"], a["displacement_every"], a["mlx_cache_limit_gb"], a["data_seed"]) \
        == ("ipo_code", 0.05, 1.0, 1e-4, 4, 2, 2, 2, 8, 8, 1031)
    assert run["mlx_cache_limit"]["limit_bytes"] == 8 << 30
    assert (tmp_path / "r" / "JUDGED").read_text().strip().endswith("step-000004")  # 2 steps/epoch, judged epoch 2


R0B_MUT = {
    "tau": ["--ipo-tau", "0.1"], "lambda": ["--ipo-anchor-lambda", "2.0"], "lr": ["--lr", "2e-4"],
    "gps": ["--groups-per-step", "8"], "judged_epoch": ["--judged-epoch", "1"], "displacement": ["--displacement-every", "4"],
    "cache": ["--mlx-cache-limit-gb", "4"], "data_seed": ["--data-seed", "1032"], "seed": ["--seed", "1032"],
    "hinge": ["--neg-row-hinge", "0.025"], "pos_anchor": ["--pos-anchor", "0.01"], "code_flag": ["--neg-code-span"],
    "masks": ["--neg-mask-spans"], "delivery_span": ["--delivery-span", "code"], "round0_too": ["--round0"],
}
R0B_SET = {"epochs": ("--max-epochs", "1"), "rpp": ("--rows-per-pass", "1"), "objective": ("--objective", "gaw"),
           "producer": ("--producer", "mlx-gpu")}
R0B_DROP = ["--summary", "--val-binding", "--val-guard-tasks", "--init"]


@pytest.mark.parametrize("mut", sorted(R0B_MUT))
def test_round0b_refuses_added_or_changed_values(tmp_path, monkeypatch, mut):
    argv, shas = _r0b_fixture(tmp_path)
    with pytest.raises(SystemExit):
        _main(monkeypatch, argv + R0B_MUT[mut], patch=lambda mp: mp.setattr(R0, "ROUND0B_SHA", shas))
    assert not (tmp_path / "r" / "JUDGED").exists()


@pytest.mark.parametrize("mut", sorted(R0B_SET))
def test_round0b_refuses_wrong_required_values(tmp_path, monkeypatch, mut):
    argv, shas = _r0b_fixture(tmp_path)
    flag, val = R0B_SET[mut]
    argv[argv.index(flag) + 1] = val
    with pytest.raises(SystemExit):
        _main(monkeypatch, argv, patch=lambda mp: mp.setattr(R0, "ROUND0B_SHA", shas))


@pytest.mark.parametrize("flag", R0B_DROP)
def test_round0b_refuses_missing_inputs(tmp_path, monkeypatch, flag):
    argv, shas = _r0b_fixture(tmp_path)
    i = argv.index(flag)
    argv = argv[:i] + argv[i + 2:]
    with pytest.raises(SystemExit):
        _main(monkeypatch, argv, patch=lambda mp: mp.setattr(R0, "ROUND0B_SHA", shas))


@pytest.mark.parametrize("which", ["init", "perm", "val_guard"])
def test_round0b_refuses_wrong_pinned_shas(tmp_path, monkeypatch, which):
    argv, shas = _r0b_fixture(tmp_path)
    bad = dict(shas, **{which: "0" * 64})
    with pytest.raises(SystemExit) as e:
        _main(monkeypatch, argv, patch=lambda mp: mp.setattr(R0, "ROUND0B_SHA", bad))
    assert "--round0b refuses" in str(e.value)


def test_round0b_refuses_changed_delivery_thresholds(tmp_path, monkeypatch):
    argv, shas = _r0b_fixture(tmp_path)

    def patch(mp):
        mp.setattr(R0, "ROUND0B_SHA", shas)
        mp.setattr(OB, "DELIVERY_THRESHOLDS", dict(OB.DELIVERY_THRESHOLDS, d_min=0.02))
    with pytest.raises(SystemExit) as e:
        _main(monkeypatch, argv, patch=patch)
    assert "thresholds" in str(e.value)


def test_round0_data_refused_without_either_preset(tmp_path, monkeypatch):
    argv, shas = _r0b_fixture(tmp_path)
    argv = [x for x in argv if x != "--round0b"]
    with pytest.raises(SystemExit) as e:
        _main(monkeypatch, argv, patch=lambda mp: mp.setattr(R0, "ROUND0B_SHA", shas))
    assert "--round0 or --round0b" in str(e.value)


def test_ipo_code_refuses_rows_without_code_span(tmp_path, monkeypatch):
    F._write_rows(tmp_path, n_groups=4, pos_spans=False)  # positives without a code span
    with pytest.raises(SystemExit) as e:
        _main(monkeypatch, _argv(tmp_path))
    assert "code_span" in str(e.value)
