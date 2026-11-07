"""CPU tests for the repair-trajectory variant of tools/b20_r0_train.py (`--objective sft_full`, PREREG_RT; kforge
PLAN_REPAIRTRAIN_2026-11-07): B20's PREREG / default path unchanged, the fail-closed RT argument checks, the full-Turn-2
mask and cotangent, the positive-only loader (+ refusals), the schedule, every branch of the judged-checkpoint rule,
the RT reads, and one END-TO-END main() run of the RT path with a fake model (no pack, no GPU, no entries)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import b20_r0_train as B  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402

DD = B.load_ddiff(B.DDIFF_DEFAULT)
B20_PREREG = {"objective": "sft_diff", "layers": [21, 39], "boundary": 20, "frozen_spec_layers": [20],
              "sites": "wq_a,wq_b,wkv,wo_a,wo_b,w1,w2,w3", "rank": 64, "alpha": 128.0, "lr_choices": (1e-4, 3e-4),
              "groups_per_step": 4, "rows_per_pass": 2, "seed": 1031, "data_seed": 1031, "steps": 224,
              "ckpt_steps": (56, 112, 168, 224), "judged": 224, "pilot_steps": 16, "ctx_train": 10, "ctx_read": 5,
              "train_subset_groups": 32, "train_subset_seed": 20261104, "heldout_groups": 40, "parity_tol": 1e-4}


def _argv(**over):
    base = {"--pack": "p", "--entries": "e", "--data": "d", "--arm": "RT1", "--data-sha": "x",
            "--train-bindings": "b", "--heldout-data": "h", "--heldout-groups": "g", "--base-identity": "i",
            "--out": "o", "--lr": "5e-5", "--objective": "sft_full", "--variant": "RT1-Q",
            "--repair-heldout": "rho", "--repair-heldout-sha": "s"}
    base.update(over)
    return [t for k, v in base.items() for t in (k, v) if v is not None]


# ------------------------------------------------------------------------------------------------ B20 unchanged
def test_b20_prereg_and_default_path_unchanged():
    assert B.PREREG == B20_PREREG
    a = B.parse_args(_argv(**{"--objective": None, "--variant": None, "--repair-heldout": None,
                              "--repair-heldout-sha": None, "--lr": "1e-4"}))
    assert a.objective == "sft_diff" and B.check_prereg(a) == (224, (56, 112, 168, 224), 224, "FULL")
    with pytest.raises(SystemExit, match="belong to --objective sft_full"):
        B.check_prereg(B.parse_args(_argv(**{"--objective": None, "--repair-heldout": None,
                                             "--repair-heldout-sha": None, "--lr": "1e-4"})))
    assert B._Args.objective == "sft_diff" and B._ArgsRT.objective == "sft_full"


def test_b20_loader_still_refuses_positive_only_groups(tmp_path):
    path, idx = _write_rt(tmp_path, 3)
    with pytest.raises(SystemExit, match="1-3 negs"):
        B.R0.load_groups(path, idx, 8192)


# ------------------------------------------------------------------------------------------------ RT args
def test_rt_prereg_and_checks():
    P = B.PREREG_RT
    for k in ("layers", "boundary", "frozen_spec_layers", "sites", "rank", "alpha", "groups_per_step", "rows_per_pass",
              "seed", "data_seed", "train_subset_groups", "train_subset_seed", "heldout_groups"):
        assert P[k] == B.PREREG[k], k
    assert P["lr_choices"] == (5e-5, 1e-4) and P["epochs"] == 2 and P["drift_max"] == -0.015
    assert B.check_prereg(B.parse_args(_argv())) == (None, None, None, "FULL")
    assert B.check_prereg(B.parse_args(_argv(**{"--variant": "RT1-KV"}) + ["--comp-wkv"]))[3] == "FULL"
    assert B.check_prereg(B.parse_args(_argv(**{"--lr": "1e-4"})))[3] == "FULL"
    smoke = _argv(**{"--repair-heldout": None, "--repair-heldout-sha": None}) + ["--smoke", "--max-steps", "2"]
    assert B.check_prereg(B.parse_args(smoke))[3] == "SMOKE"
    bad = [_argv(**{"--variant": None}), _argv(**{"--variant": "B20-39-KV"}), _argv(**{"--variant": "RT1-KV"}),
           _argv() + ["--comp-wkv"], _argv(**{"--lr": "3e-4"}), _argv(**{"--lr": "2e-5"}), _argv() + ["--pilot"],
           _argv(**{"--repair-heldout": None, "--repair-heldout-sha": None}), _argv(**{"--repair-heldout-sha": None}),
           _argv() + ["--max-steps", "3"], _argv() + ["--smoke-groups", "3"]]
    for argv in bad:
        with pytest.raises(SystemExit):
            B.check_prereg(B.parse_args(argv))


# ------------------------------------------------------------------------------------------------ mask / loader
def _rt_row(k, n_prompt=8, pre=3, code=12, post=2):
    ids = list(range(100 + k, 100 + k + n_prompt)) + list(range(900, 900 + pre)) + \
        list(range(2000 + 31 * k, 2000 + 31 * k + code)) + list(range(950, 950 + post)) + [B.EOS]
    return {"input_ids": ids, "loss_start": n_prompt}, (pre, pre + code)


def _write_rt(tmp, n, stratum="repair_t2", over=None, name="rt", task0=0):
    rows, meta = [], []
    for k in range(n):
        r, span = _rt_row(k + task0)
        rows.append(r)
        meta.append({"task": f"t{k + task0}", "group": k, "role": "pos", "weight": 1.0,
                     "tokens": len(r["input_ids"]) - r["loss_start"], "code_span": list(span),
                     "code_spans_nocomment": [list(span)], "stratum": stratum if not callable(stratum) else stratum(k)})
    for i, o in (over or {}).items():
        meta[i].update(o)
    path = tmp / f"{name}.rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    Path(str(path) + ".meta.json").write_text(json.dumps(meta))
    idx = {T.tokens_hex(r["input_ids"][:-1]): tmp / "entries" / f"{name}{i}" for i, r in enumerate(rows)}
    return path, idx


def test_sft_full_mask_covers_every_turn2_token_incl_eos(tmp_path):
    path, idx = _write_rt(tmp_path, 3)
    groups, sha, strata = B.load_rt_groups(path, idx, 8192)
    assert len(groups) == 3 and all(len(g) == 1 for g in groups) and strata == {"repair_t2": 3} and len(sha) == 64
    for g in groups:
        p = g[0]
        n = len(p["input_ids"]) - p["loss_start"]
        assert p["mask"].all() and p["mask"].shape == (n,) and p["mask_info"]["m_size"] == n
        w = B.sft_diff_scale(p["mask"])(None)  # the training loop's cotangent on this row
        assert np.allclose(w, 1.0 / n) and w[-1] == np.float32(1.0 / n)  # EOS supervised too
        assert p["code_span"][0] > 0  # prose before the code is inside the supervised span


def test_rt_loader_refusals(tmp_path):
    for over, match in (({0: {"stratum": "test_only"}}, "test_only"), ({1: {"stratum": "ho_solve"}}, "ho_solve"),
                        ({2: {"stratum": None}}, "stratum"), ({0: {"code_span": [0, 999]}}, "code_span")):
        path, idx = _write_rt(tmp_path, 3, over=over)
        with pytest.raises(SystemExit, match=match):
            B.load_rt_groups(path, idx, 8192)
    path, idx = _write_rt(tmp_path, 3, over={1: {"group": 0}})  # two rows in one group
    with pytest.raises(SystemExit, match="exactly one positive"):
        B.load_rt_groups(path, idx, 8192)
    path, idx = _write_rt(tmp_path, 3, over={1: {"role": "neg", "weight": -1.0, "group": 0}})
    with pytest.raises(SystemExit):
        B.load_rt_groups(path, idx, 8192)
    path, idx = _write_rt(tmp_path, 3)
    idx.pop(next(iter(idx)))
    with pytest.raises(SystemExit, match="no prefix entry"):
        B.load_rt_groups(path, idx, 8192)
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    rows[0]["input_ids"][-1] = 5  # no EOS
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    meta = json.loads(Path(str(path) + ".meta.json").read_text())
    idx = {T.tokens_hex(r["input_ids"][:-1]): tmp_path / f"e{i}" for i, r in enumerate(rows)}
    with pytest.raises(SystemExit, match="EOS"):
        B.load_rt_groups(path, idx, 8192)
    assert meta[0]["stratum"] == "repair_t2"


def test_rt_heldout_loader(tmp_path):
    path, idx = _write_rt(tmp_path, 6, stratum=lambda k: "ho_solve" if k < 3 else "ho_fail", name="ho")
    groups, sha, counts = B.load_rt_heldout(path, idx, 8192)
    assert counts == {"ho_solve": 3, "ho_fail": 3}
    path, idx = _write_rt(tmp_path, 4, stratum=lambda k: "ho_solve" if k < 3 else "ho_fail", name="ho2")
    with pytest.raises(SystemExit, match=">= 3 rows per stratum"):
        B.load_rt_heldout(path, idx, 8192)
    path, idx = _write_rt(tmp_path, 6, name="ho3")  # training stratum in the held-out file
    with pytest.raises(SystemExit):
        B.load_rt_heldout(path, idx, 8192)


# ------------------------------------------------------------------------------------------------ schedule / judged
def test_rt_schedule():
    assert B.rt_schedule(150) == (76, (19, 38, 57, 76), (38, 76), 38)
    assert B.rt_schedule(60) == (30, (8, 15, 22, 30), (15, 30), 15)
    assert B.rt_schedule(200) == (100, (25, 50, 75, 100), (50, 100), 50)
    for g in (59, 401):
        with pytest.raises(SystemExit):
            B.rt_schedule(g)


def test_rt_judged_every_branch():
    assert B.rt_judged({38: -0.001, 76: -0.010}, 38, 76)[:2] == (76, "E2")
    assert B.rt_judged({38: -0.010, 76: -0.015}, 38, 76)[:2] == (76, "E2")  # the bar itself is within
    assert B.rt_judged({38: -0.010, 76: -0.020}, 38, 76)[:2] == (38, "E1")
    assert B.rt_judged({38: -0.030, 76: -0.020}, 38, 76)[:2] == (38, "DRIFTED")
    assert B.rt_judged({38: -0.001}, 38, 76)[:2] == (38, "UNDECIDABLE")
    assert B.rt_judged({38: float("nan"), 76: 0.0}, 38, 76)[:2] == (38, "UNDECIDABLE")
    assert B.rt_judged({38: None, 76: 0.0}, 38, 76)[:2] == (38, "UNDECIDABLE")


# ------------------------------------------------------------------------------------------------ reads
def test_rt_reads(tmp_path):
    path, idx = _write_rt(tmp_path, 8, stratum=lambda k: "ho_solve" if k < 4 else "ho_fail", name="ho")
    groups, _, _ = B.load_rt_heldout(path, idx, 8192)
    rows = [g[0] for g in groups]
    ref = {B.R0.row_id(r): -np.ones(len(r["input_ids"]) - r["loss_start"], np.float32) for r in rows}
    lps = {}
    for r in rows:
        lp = -np.ones(len(r["input_ids"]) - r["loss_start"], np.float32)
        lp += 0.2 if r["stratum"] == "ho_solve" else -0.1
        lps[B.R0.row_id(r)] = lp
    rd = B.repair_ho_read(rows, lps, ref)
    assert rd["n_solve"] == 4 and rd["n_fail"] == 4
    assert rd["dP_solve"] == pytest.approx(0.2, abs=1e-6) and rd["dP_fail"] == pytest.approx(-0.1, abs=1e-6)
    assert rd["contrast"] == pytest.approx(0.3, abs=1e-6) and rd["p_solve_up"] == pytest.approx(1 / 16)
    assert rd["p_contrast"] < 0.05  # 1 / C(8, 4) = 0.014 exactly; seeded estimate
    z = B.repair_ho_read(rows, {k: v.copy() for k, v in ref.items()}, ref)
    assert z["dP_solve"] == 0.0 and all(x["dP_full"] == 0.0 for x in z["rows"]) and z["p_contrast"] > 0.5
    tr = B.train_read_rt(groups, lps, ref)
    assert tr["masked_nll"]["mean"] == pytest.approx(0.95, abs=1e-6)
    assert tr["dP_full"] == pytest.approx(0.05, abs=1e-6) and tr["dP_code"] == pytest.approx(0.05, abs=1e-6)
    assert B.label_perm_p([1.0, 1.0], []) != B.label_perm_p([1.0, 1.0], [])  # nan when a side is empty
    assert B.drift_of({"rows": [{"c_full": -0.01}, {"c_full": -0.03}]}) == pytest.approx(-0.02)


# ------------------------------------------------------------------------------------------------ end-to-end main (RT)
class _FakeModel:
    """logprob = base + 0.01 * scale * sum(lora w), with the sign + for rows that end in EOS (positives) and - for the
    held-out negatives, so training (w grows) moves positives up and the held-out drift down."""

    def __init__(self, pack, **kw):
        self.layers, self.boundary, self.spec_layers = tuple(range(21, 40)), 20, (20,)
        self.kv_ratio, self.spec_kv_source, self.weights, self.spec_weights = 2, 20, {}, {}
        self.grad_calls = 0

    def _comp_for(self, lora, scale):
        return None

    def load_row(self, entry, n, comp=None):  # the batched read path only; --read-batch 1 never calls it
        raise AssertionError("batched path used")

    def logprob(self, row, lora, scale):
        n = len(row["input_ids"]) - row["loss_start"]
        sgn = 1.0 if row["input_ids"][-1] == B.EOS else -3.0
        return (-0.5 - 0.001 * (np.arange(n) % 7) + sgn * 0.01 * scale * float(np.sum(lora["w"]))).astype(np.float32)

    def rows_grads(self, rows, lora, scale, fns):
        self.grad_calls += len(rows)
        out = []
        for r, fn in zip(rows, fns):
            w = fn(None)
            assert w.shape == (len(r["input_ids"]) - r["loss_start"],) and np.allclose(w, 1.0 / len(w))
            out.append(({"w": -np.ones(4, np.float32)}, {"route_flips_recompute": 0, "logp": self.logprob(r, lora, scale)}))
        return out


def _write_heldout(tmp, n_tasks=4):
    rows, meta = [], []
    for t in range(n_tasks):
        for role, k in (("pos", 0), ("neg", 1)):
            r, span = _rt_row(500 + 10 * t + k)
            if role == "neg":
                r["input_ids"] = r["input_ids"][:-1]
            rows.append(r)
            meta.append({"task": f"h{t}", "group": t, "role": role, "weight": 1.0 if role == "pos" else -1.0,
                         "tokens": len(r["input_ids"]) - r["loss_start"], "code_span": list(span),
                         "neg_class": None if role == "pos" else "incorrect", "format_clean": True})
    p = tmp / "round0.rows.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    Path(str(p) + ".meta.json").write_text(json.dumps(meta))
    g = tmp / "groups.txt"
    g.write_text("".join(f"{t}\th{t}\n" for t in range(n_tasks)))
    return p, g, rows


def test_main_rt_end_to_end_with_fake_model(tmp_path, monkeypatch):
    import hashlib
    data, idx = _write_rt(tmp_path, 60)
    rho, ridx = _write_rt(tmp_path, 6, stratum=lambda k: "ho_solve" if k < 3 else "ho_fail", name="ho", task0=100)
    hdata, hgroups, hrows = _write_heldout(tmp_path)
    idx.update(ridx)
    idx.update({T.tokens_hex(r["input_ids"][:-1]): tmp_path / "entries" / f"h{i}" for i, r in enumerate(hrows)})
    for d in set(idx.values()):
        d.mkdir(parents=True, exist_ok=True)
        (d / "entry.json").write_text(json.dumps({"sha256": "e" + d.name}))
    (tmp_path / "bind.json").write_text("[]")
    (tmp_path / "bi.json").write_text(json.dumps({"base_identity": {"x": 1}}))
    models = []

    def model_ctor(pack, **kw):
        models.append(_FakeModel(pack, **kw))
        return models[-1]

    def save_ckpt(out, step, lora, opt, state, args, bi):
        d = out / "ckpt" / f"step-{step:06d}"
        d.mkdir(parents=True)
        (d / "state.json").write_text(json.dumps(dict(state, objective=args.objective, w=float(np.sum(lora["w"])))))
        return d
    monkeypatch.setattr(B, "require_tier_a", lambda: {"tier": "fake"})
    monkeypatch.setattr(B.benchlib, "environment", lambda tree: {"device": {"device_name": "fake-chip"}})
    monkeypatch.setattr(B.T, "Model", model_ctor)
    monkeypatch.setattr(B.T, "index_entries", lambda *roots: idx)
    monkeypatch.setattr(B.T, "verify_training_entries", lambda dirs, allowed, boundary: {"per_entry": {d: {} for d in dirs}, "mix": {}})
    monkeypatch.setattr(B, "draw_or_load_init", lambda a, model, sites, out: ({"w": np.zeros(4, np.float32)}, "init0", {"source": "fake"}))
    monkeypatch.setattr(B.T, "lora_to_tensors", lambda lora: {k: np.asarray(v, np.float32) for k, v in lora.items()})
    monkeypatch.setattr(B.T, "tensors_to_lora", lambda t, layers, sites: dict(t))
    monkeypatch.setattr(B.R0, "save_ckpt", save_ckpt)
    monkeypatch.setitem(B.PREREG, "heldout_groups", 4)
    out = tmp_path / "run"
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    argv = ["--pack", "p", "--entries", str(tmp_path), "--data", str(data), "--arm", "RT1", "--data-sha", sha(data),
            "--train-bindings", str(tmp_path / "bind.json"), "--heldout-data", str(hdata), "--heldout-groups",
            str(hgroups), "--base-identity", str(tmp_path / "bi.json"), "--out", str(out), "--lr", "5e-5",
            "--objective", "sft_full", "--variant", "RT1-Q", "--repair-heldout", str(rho),
            "--repair-heldout-sha", sha(rho), "--read-batch", "1", "--no-power-check"]
    B.main(argv)
    run = json.loads((out / "run.json").read_text())
    assert run["mode"] == "FULL" and run["steps_total"] == 30 and run["ckpt_steps"] == [8, 15, 22, 30]
    assert run["rt"]["read_steps"] == [15, 30] and run["rt"]["e1"] == 15 and run["prereg"]["objective"] == "sft_full"
    assert run["rt"]["repair_heldout"]["rows"] == 6 and run["masked_tokens_per_epoch"] == 60 * 18
    assert sorted(p.name for p in out.glob("heldout-step-*.json")) == [
        "heldout-step-000000.json", "heldout-step-000015.json", "heldout-step-000030.json"]
    assert sorted(p.name for p in (out / "ckpt").iterdir()) == [f"step-{s:06d}" for s in (8, 15, 22, 30)]
    assert json.loads((out / "ckpt/step-000030/state.json").read_text())["objective"] == "sft_full"
    assert models[0].grad_calls == 2 * 60  # 2 epochs, positives only
    r0 = json.loads((out / "heldout-step-000000.json").read_text())
    assert r0["drift"] == 0.0 and r0["repair_ho"]["dP_solve"] == 0.0 and r0["train"]["dP_full"] == 0.0
    r2 = json.loads((out / "heldout-step-000030.json").read_text())
    assert r2["repair_ho"]["dP_solve"] > 0 and r2["train"]["masked_nll_drop"] > 0 and r2["drift"] < 0
    j = json.loads((out / "RT_JUDGED.json").read_text())
    want = B.rt_judged({15: json.loads((out / "heldout-step-000015.json").read_text())["drift"], 30: r2["drift"]}, 15, 30)
    assert (j["step"], j["label"]) == want[:2]
    assert (out / "JUDGED").read_text().strip().endswith(f"step-{j['step']:06d}") and (out / "FULL").exists()
    # the same run with a repair held-out task inside the training data is refused
    data2, idx2 = _write_rt(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path, 60, name="rt2", task0=100)
    idx.update(idx2)
    for d in set(idx2.values()):
        d.mkdir(parents=True, exist_ok=True)
        (d / "entry.json").write_text("{}")
    argv2 = list(argv)
    argv2[argv2.index("--data") + 1], argv2[argv2.index("--data-sha") + 1] = str(data2), sha(data2)
    argv2[argv2.index("--out") + 1] = str(tmp_path / "run2")
    with pytest.raises(SystemExit, match="repair held-out tasks"):
        B.main(argv2)
    assert math.isfinite(j["drift"]["30"])


# ------------------------------------------------------------------------------------------------ end-to-end (FakeB20)
def _rt_setup(tmp, n_train=60, n_rho=6):
    """test_b20_sft_diff's harness (real init_lora / export / save_ckpt / entry receipts) with RT data: positive-only
    training groups, the 40 round-0 held-out groups, and a repair held-out file (3 ho_solve + 3 ho_fail)."""
    import hashlib
    import test_b20_sft_diff as H
    ents = tmp / "entries"
    counter = [0]
    ho, hmeta = H._groups_file(tmp, "round0.rows.jsonl", 40, "ho", counter, ents, 20, training=False)
    (tmp / "ho-groups.txt").write_text("".join(f"{m['group']}\t{m['task']}\n" for m in hmeta if m["role"] == "pos"))

    def pos_file(name, n, strat, task):
        rows, meta = [], []
        for k in range(n):
            base_tok = 50000 + 100 * counter[0]
            counter[0] += 1
            ids = list(range(base_tok, base_tok + 8)) + [900, 901, 902] + list(range(base_tok + 20, base_tok + 40)) + [950, B.EOS]
            rows.append({"input_ids": ids, "loss_start": 8})
            meta.append({"task": task(k), "group": k, "role": "pos", "weight": 1.0, "tokens": len(ids) - 8,
                         "code_span": [3, 23], "code_spans_nocomment": [[3, 23]], "stratum": strat(k)})
            H._entry_dir(ents / f"rt{counter[0]}", ids, 20)
        p = tmp / name
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        Path(str(p) + ".meta.json").write_text(json.dumps(meta))
        return p
    data = pos_file("rt.rows.jsonl", n_train, lambda k: "repair_t2", lambda k: f"tr{k}")
    rho = pos_file("rt-ho.rows.jsonl", n_rho, lambda k: "ho_solve" if k < n_rho // 2 else "ho_fail", lambda k: f"dv{k}")
    (tmp / "bind.json").write_text(json.dumps([{"producer": "dsv41-cpu", "binding_sha256": "b" * 64}]))
    (tmp / "base.json").write_text(json.dumps({"base_identity": {"fake": True}}))
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    return ["--pack", str(tmp / "pack"), "--entries", str(ents), "--data", str(data), "--arm", "RT1-TEST",
            "--data-sha", sha(data), "--train-bindings", str(tmp / "bind.json"), "--heldout-data", str(ho),
            "--heldout-groups", str(tmp / "ho-groups.txt"), "--base-identity", str(tmp / "base.json"), "--lr", "5e-5",
            "--no-power-check", "--objective", "sft_full", "--variant", "RT1-Q", "--repair-heldout", str(rho),
            "--repair-heldout-sha", sha(rho)]


def test_main_rt_full_end_to_end_fakeb20(tmp_path, monkeypatch):
    import test_b20_sft_diff as H
    H._patch(monkeypatch)
    out = tmp_path / "run"
    B.main(_rt_setup(tmp_path) + ["--out", str(out)])
    run = json.loads((out / "run.json").read_text())
    assert run["mode"] == "FULL" and run["steps_total"] == 30 and run["ckpt_steps"] == [8, 15, 22, 30]
    assert run["judged"] == "rt_judged" and run["rt"]["read_steps"] == [15, 30] and run["prereg"]["objective"] == "sft_full"
    assert run["strata"] == {"repair_t2": 60} and run["masked_tokens_per_epoch"] == 60 * 25 and run["mask_frac"]["mean"] == 1.0
    assert run["ref_reused"] == {"heldout": False, "train_subset": False, "repair_ho": False}
    assert run["init"]["source"] == "fresh" and run["init"]["comp_wkv"] == []
    assert set(H.FakeB20.calls) == {"pos"} and len(H.FakeB20.calls) == 2 * 60
    assert sorted(p.name for p in out.glob("heldout-step-*.json")) == [f"heldout-step-{s:06d}.json" for s in (0, 15, 30)]
    cfg = json.loads((out / "ckpt" / "step-000030" / "adapter" / "adapter_config.json").read_text())
    assert cfg["training"]["objective"] == "sft_full" and cfg["adapter_layers"] == list(range(21, 40))
    rd0 = json.loads((out / "heldout-step-000000.json").read_text())
    assert rd0["drift"] == 0.0 and rd0["train"]["dP_full"] == 0.0 and rd0["repair_ho"]["n_solve"] == 3
    rd = json.loads((out / "heldout-step-000030.json").read_text())
    assert rd["train"]["masked_nll_drop"] != 0.0 and rd["drift"] != 0.0 and rd["repair_ho"]["dP_solve"] != 0.0
    j = json.loads((out / "RT_JUDGED.json").read_text())
    d15 = json.loads((out / "heldout-step-000015.json").read_text())["drift"]
    assert (j["step"], j["label"]) == B.rt_judged({15: d15, 30: rd["drift"]}, 15, 30)[:2]
    assert (out / "JUDGED").read_text().strip().endswith(f"step-{j['step']:06d}") and (out / "FULL").exists()
