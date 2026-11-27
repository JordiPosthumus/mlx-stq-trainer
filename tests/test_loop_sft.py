"""CPU tests of the looped-DeepSeek SFT loop (exl3_mlx.loop_sft) on the synthetic stem-mode model: depth sampling,
replayable data plans, training lowers the supervised loss with the KL anchor and the </think> guard on, an exact
resume, and held-out NLL at T = 1 staying the stock model's."""
import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx import loop as LP
from exl3_mlx import loop_sft as S
from test_loop import V, _model

STOP = 7


@pytest.fixture(scope="module", autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def _rows():
    g = np.random.default_rng(3)
    rows = []
    for i in range(4):
        s = 26 + 2 * i
        ids = [int(x) for x in g.integers(10, V, s + 1)]
        r = {"entry": 300 + i, "input_ids": ids, "loss_start": 8, "kind": "sup", "mode": "direct", "think_end": None,
             "think_tokens": 0, "i": i}
        if i == 1:  # a thinking row: </think> at position 15
            ids[15] = STOP
            r.update(mode="think", think_end=15, think_tokens=7)
        rows.append(r)
    ret = [{"entry": 400, "input_ids": [int(x) for x in g.integers(10, V, 31)], "loss_start": 1, "kind": "ret",
            "mode": "direct", "think_end": None, "i": 9}]
    return rows, ret


def _trainer(tmp_path, rows=None, **kw):
    m = _model(core=(22, 24), passes=3, mode="stem")
    m.stop_id = STOP
    m.set_loop(m.new_loop())
    sup, ret = rows or _rows()
    base = dict(steps=8, rows_per_step=2, rows_per_pass=2, max_train_passes=3, ret_frac=0.25, lr=3e-2, gate_lr_mult=1.0,
                lora_lr=1e-2, kl_window=8, kl_topk=16, lam_stop=0.5, stop_ce_mask_below=10, seed=1)
    cfg = S.SFTConfig(**{**base, **kw})
    return S.LoopSFT(m, sup, ret, cfg, tmp_path, log=lambda r: None)


def test_sample_depth_distribution():
    import random
    rng = random.Random(0)
    d = [S.sample_depth(rng, 4, 0.5) for _ in range(4000)]
    assert set(d) == {2, 3, 4} and abs(d.count(2) / 4000 - 0.5) < 0.03
    assert {S.sample_depth(rng, 3, 0.65) for _ in range(200)} == {2, 3}


def test_plan_is_replayable(tmp_path):
    a, b = _trainer(tmp_path / "a"), _trainer(tmp_path / "b")
    for step in range(5):
        pa, pb = a.plan(step), b.plan(step)
        assert [([r["i"] for r in g], t) for g, t in pa] == [([r["i"] for r in g], t) for g, t in pb]


def test_training_lowers_supervised_loss_and_keeps_T1_stock(tmp_path):
    tr = _trainer(tmp_path)
    sup = tr.sup
    stock = S.val_nll(tr.m, sup, [1])[1]
    before = S.val_nll(tr.m, sup, [2])[2]
    assert before == pytest.approx(stock)  # the loop at init is the stock model
    recs = [tr.train_step() for _ in range(8)]
    assert all(np.isfinite(r["grad_norm"]) for r in recs)
    assert any(r["kl"] > 0 for r in recs)
    after = S.val_nll(tr.m, sup, [1, 2])
    assert after[1] == pytest.approx(stock, abs=0)  # T = 1 never moves (stem: no adapter at one pass)
    assert after[2] < before - 1e-3
    assert LP.entry_stats(tr.m.loop)["p1"]["gs_absmax"] > 0


def test_resume_is_exact(tmp_path):
    a = _trainer(tmp_path / "a")
    for _ in range(3):
        a.train_step()
    b = _trainer(tmp_path / "b")
    for _ in range(2):
        b.train_step()
    d = b.save()
    c = _trainer(tmp_path / "c")
    c.load(d)
    c.train_step()
    pa, pc = LP.loop_to_tensors(a.m.loop), LP.loop_to_tensors(c.m.loop)
    assert all(np.array_equal(pa[k], pc[k]) for k in pa)
    assert c.step == a.step == 3


def test_estimate_rule():
    est = S.estimate([10, 10, 12, 11, 30], 100)
    assert est["p90_s"] > est["p50_s"] and est["projected_h"] >= 100 * est["p90_s"] * 1.15 / 3600


def test_control_arm_trains_at_T1_against_the_stock_teacher(tmp_path):
    """--control: the same core + coda LoRA trained at one pass (no loop); its KL teacher is still the stock model."""
    tr = _trainer(tmp_path, control=True)
    m, sup = tr.m, tr.sup
    m.control = False
    stock = S.val_nll(m, sup, [1])[1]
    m.control = True
    assert S.val_nll(m, sup, [1])[1] == pytest.approx(stock, abs=0)  # control at init == stock
    # the teacher recomputes the stock core even when the control's adapters are open
    g = np.random.default_rng(4)
    for part in ("core_lora", "coda_lora"):
        for L, d in m.loop[part].items():
            m.loop[part][L] = {s: (x, mx.array((0.2 * g.standard_normal(y.shape)).astype(np.float32)))
                               for s, (x, y) in d.items()}
    m.passes = 1
    m.control = False
    sh, sp = m.final_states(sup[:2], tr.none, 2.0)
    m.control = True
    seen = {}

    def head_fn(i, h, pre, teacher):
        seen[i] = teacher
        return mx.ones(h.shape, dtype=h.dtype), mx.ones(pre.shape, dtype=pre.dtype), {}

    m.rows_grads_fn(sup[:2], tr.none, 2.0, head_fn, teacher=True)
    assert all(mx.array_equal(seen[i][0], sh[i]).item() for i in range(2))
    tr2 = _trainer(tmp_path / "b", control=True)
    before = S.val_nll(tr2.m, tr2.sup, [1])[1]
    recs = [tr2.train_step() for _ in range(6)]
    assert all(set(r["depths"]) == {1} for r in recs)
    assert S.val_nll(tr2.m, tr2.sup, [1])[1] < before - 1e-3
    assert LP.entry_stats(tr2.m.loop)["p1"]["gs_absmax"] == 0  # the control never touches the entries


def test_lr_groups_give_the_gates_their_own_rate():
    cfg = S.SFTConfig(lr=1e-4, gate_lr_mult=20.0, lora_lr=3e-5)
    lr_of, wd_of = S.lr_groups(cfg, 0.5)
    assert lr_of("loop.entry.p1.gs") == pytest.approx(1e-3) and lr_of("loop.entry.p2.gm") == pytest.approx(1e-3)
    assert lr_of("loop.entry.p1.a") == pytest.approx(5e-5) and lr_of("loop.entry.p1.b") == pytest.approx(5e-5)
    assert lr_of("loop.core.lora.24.wq_a.a") == pytest.approx(1.5e-5)
    assert wd_of("loop.entry.p1.gs") == 0.0 and wd_of("loop.entry.p1.a") == cfg.wd
    assert S.SFTConfig().gate_lr_mult == 20.0  # the default lifts the Adam ceiling (review 2026-11-27)


def test_gate_mult_opens_the_gate_at_the_real_lr_and_the_ablation_sees_it(tmp_path):
    """At the real lr (1e-4) a 1x gate stays inside its tiny Adam budget; 20x moves it ~20x further, and the
    gates-zeroed T=2 ablation then differs from the trained T=2 (the loop is doing something)."""
    real = dict(lr=1e-4, lora_lr=3e-5, steps=40, lam_stop=0.0)
    runs = {}
    for mult in (1.0, 20.0):
        tr = _trainer(tmp_path / f"m{mult}", gate_lr_mult=mult, **real)
        recs = [tr.train_step() for _ in range(12)]
        runs[mult] = (tr, recs)
        b = recs[-1]["gate_budget"]
        assert b == pytest.approx(S.gate_budget(tr.cfg, 12)) and b > 0
        assert 0 < recs[-1]["entry"]["p1"]["gs_budget_frac"] <= 1.0 + 1e-6
        assert all(r["grad_norm_entry"] > 0 and r["grad_norm_lora"] > 0 for r in recs)
    g1 = runs[1.0][1][-1]["entry"]["p1"]["gs_absmax"]
    g20 = runs[20.0][1][-1]["entry"]["p1"]["gs_absmax"]
    assert g20 > 10 * g1
    tr = runs[20.0][0]
    trained = S.val_nll(tr.m, tr.sup, [2])[2]
    zeroed = S.val_nll(tr.m, tr.sup, [2], zero_gates=True)[2]
    assert abs(zeroed - trained) > 1e-6
    assert S.val_nll(tr.m, tr.sup, [2])[2] == trained  # the ablation restored the trained gates
    assert LP.entry_stats(tr.m.loop)["p1"]["gs_absmax"] == g20


def test_resume_refuses_another_config_or_other_rows(tmp_path):
    a = _trainer(tmp_path / "a", control=True)
    a.train_step()
    d = a.save()
    with pytest.raises(ValueError, match="control"):
        _trainer(tmp_path / "b").load(d)  # the control resumed without --control
    with pytest.raises(ValueError, match="steps"):
        _trainer(tmp_path / "c", control=True, steps=9).load(d)
    sup, ret = _rows()
    with pytest.raises(ValueError, match="rows differ"):
        _trainer(tmp_path / "e", rows=(sup[1:], ret), control=True).load(d)
    ok = _trainer(tmp_path / "f", control=True)
    ok.load(d)
    assert ok.step == 1
