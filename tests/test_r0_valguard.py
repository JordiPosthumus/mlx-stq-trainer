"""--val-guard-tasks (coordinator S1, 2026-10-31): the displacement guard ALSO runs on a val-task subset (the twin-free
tasks) and aborts if EITHER the all-task or the subset statistic trips; strictly additive. Through tools/r0_train.main()
on the fake linear model, with lr 0 (the adapter never moves) and a planted per-task drift of the val positives'
log-prob after the first optimizer step, so each fixture moves exactly the rows it names."""
import json

import numpy as np
import pytest

import test_r0_flags as F
import test_r0_gaw as G
import test_r0_round0 as RR
from exl3_mlx import stqtrain as T

R0 = G.R0
GUARD = ("t0", "t1")  # RR._round0_argv writes these as the guard file


def _drift(mp, tasks, nats, after_step=1):
    """Val/train positives of `tasks` lose `nats` of mean log-prob once `after_step` optimizer steps have run."""
    steps = {"n": 0}
    orig_adam, orig_lp = T.clip_and_adam, G.FakeModel.logprob

    def adam(*a, **k):
        steps["n"] += 1
        return orig_adam(*a, **k)

    def logprob(self, row, lora, scale):
        lp = orig_lp(self, row, lora, scale)
        if steps["n"] >= after_step and row.get("role") == "pos" and row.get("task") in tasks:
            lp = (lp - np.float32(nats)).astype(np.float32)
        return lp

    mp.setattr(T, "clip_and_adam", adam)
    mp.setattr(G.FakeModel, "logprob", logprob)


def _log(tmp):
    return [json.loads(x) for x in (tmp / "r" / "log.jsonl").read_text().splitlines()]


def _run(tmp, mp, extra=()):
    RR._main(mp, RR._round0_argv(tmp, ["--lr", "0", *extra]))


def test_guard_subset_drift_aborts(tmp_path, monkeypatch):
    """Only the guard tasks drift (0.08 on 2 of 4 positives: all-task mean -0.04 does NOT trip, subset -0.08 does)."""
    F._write_rows(tmp_path, n_groups=4, pos_spans=True)
    _drift(monkeypatch, set(GUARD), 0.08)
    with pytest.raises(SystemExit) as e:
        _run(tmp_path, monkeypatch)
    assert "val-guard-tasks" in str(e.value), e.value
    r = tmp_path / "r"
    assert (r / "ABORTED").exists() and not (r / "JUDGED").exists() and not (r / "export").exists()
    assert not (r / "delivery.json").exists()
    ev = [x for x in _log(tmp_path) if x["event"] == "eval" and x["step"] > 0][-1]
    assert ev["val_pos_lbar"] > _log(tmp_path)[2]["val_pos_lbar"] - 0.05  # the all-task statistic alone would pass


def test_twin_only_drift_keeps_all_task_behaviour(tmp_path, monkeypatch):
    """Only the NON-guard (twin) tasks drift: below 0.05 on all tasks -> judged as before; above -> aborted as before
    (the all-task guard is unchanged, with the all-task message)."""
    F._write_rows(tmp_path, n_groups=4, pos_spans=True)
    twins = {"t2", "t3"}
    _drift(monkeypatch, twins, 0.08)  # all-task mean -0.04, guard subset 0
    _run(tmp_path, monkeypatch)
    assert (tmp_path / "r" / "JUDGED").exists() and not (tmp_path / "r" / "ABORTED").exists()

    t2 = tmp_path / "second"
    t2.mkdir()
    F._write_rows(t2, n_groups=4, pos_spans=True)
    monkeypatch.undo()
    _drift(monkeypatch, twins, 0.2)  # all-task mean -0.1
    with pytest.raises(SystemExit) as e:
        _run(t2, monkeypatch)
    assert "(all val tasks)" in str(e.value) and (t2 / "r" / "ABORTED").exists()


def test_guard_at_displacement_probe(tmp_path, monkeypatch):
    """The cheap probe (every 8 steps between full evals) checks the subset too: 36 groups -> 9 steps/epoch, full
    evals at steps 4 and 9, probe at 8; the guard tasks drift from step 5 on -> aborted AT the probe."""
    F._write_rows(tmp_path, n_groups=36, pos_spans=True)
    (tmp_path / "guard36.txt").write_text("t0\nt1\nt2\nt3\n")
    _drift(monkeypatch, {"t0", "t1", "t2", "t3"}, 0.3, after_step=5)
    argv = RR._round0_argv(tmp_path, ["--lr", "0"])
    argv[argv.index("--val-guard-tasks") + 1] = str(tmp_path / "guard36.txt")
    with pytest.raises(SystemExit) as e:
        RR._main(monkeypatch, argv)
    assert "val-guard-tasks" in str(e.value)
    log = _log(tmp_path)
    probe = [x for x in log if x["event"] == "displacement_check"]
    assert [x["step"] for x in probe] == [8]
    assert probe[0]["val_pos_lbar_guard"] < probe[0]["step0_guard"] - 0.05
    assert probe[0]["val_pos_lbar"] > probe[0]["step0"] - 0.05  # 4 of 36 positives: the all-task guard alone passes
    assert log[-1]["event"] == "done" and log[-1]["steps"] == 8
    assert (tmp_path / "r" / "ABORTED").exists() and not (tmp_path / "r" / "JUDGED").exists()


def test_both_metric_sets_logged_and_sha_recorded(tmp_path, monkeypatch):
    import hashlib
    F._write_rows(tmp_path, n_groups=4, pos_spans=True)
    _run(tmp_path, monkeypatch)
    keys = ("val_acc", "val_margin", "val_pos_lbar", "val_pairs", "val_acc_clean", "val_margin_clean",
            "val_acc_dirty", "val_margin_dirty")
    evals = [x for x in _log(tmp_path) if x["event"] == "eval"]
    assert len(evals) >= 2
    for ev in evals:
        for k in keys:
            assert k in ev and f"{k}_guard" in ev, (k, ev)
        assert ev["val_pairs_guard"] < ev["val_pairs"]
    run = json.loads((tmp_path / "r" / "run.json").read_text())
    g = tmp_path / "guard.txt"
    assert run["val_guard"]["sha256"] == hashlib.sha256(g.read_bytes()).hexdigest()
    assert run["val_guard"]["tasks"] == list(GUARD) and run["val_guard"]["n_val_tasks"] == 4
    assert _log(tmp_path)[0]["val_guard"]["sha256"] == run["val_guard"]["sha256"]


def test_guard_values_match_independent_subset_mean(tmp_path, monkeypatch):
    """The _guard statistics equal the all-task statistics recomputed on a val file holding only the guard tasks."""
    F._write_rows(tmp_path, n_groups=4, pos_spans=True)
    _run(tmp_path, monkeypatch)
    ev0 = [x for x in _log(tmp_path) if x["event"] == "eval"][0]
    fm = G.FakeModel("x")
    lora = T.init_lora(fm.weights, G.LAYERS, G.SITES, G.RANK, 1031)
    rows = [json.loads(x) for x in (tmp_path / "val.rows.jsonl").read_text().splitlines()]
    meta = json.loads((tmp_path / "val.rows.jsonl.meta.json").read_text())
    pos = [float(np.mean(fm.logprob({"i": i, "input_ids": r["input_ids"], "loss_start": r["loss_start"],
                                     "role": "pos", "task": m["task"]}, lora, 128.0 / G.RANK), dtype=np.float64))
           for i, (r, m) in enumerate(zip(rows, meta)) if m["role"] == "pos" and m["task"] in GUARD]
    assert abs(ev0["val_pos_lbar_guard"] - float(np.mean(pos))) < 1e-9


@pytest.mark.parametrize("content", ["", "# only a comment\n", "t0\nnot_a_val_task\n", "t0\nt0\n"])
def test_bad_guard_file_refused(tmp_path, monkeypatch, content):
    F._write_rows(tmp_path, n_groups=4, pos_spans=True)
    argv = RR._round0_argv(tmp_path)
    (tmp_path / "guard.txt").write_text(content)
    with pytest.raises(SystemExit) as e:
        RR._main(monkeypatch, argv)
    assert "--val-guard-tasks" in str(e.value)


def test_without_flag_outside_round0_logs_no_guard(tmp_path, monkeypatch):
    """Non-round0 runs without the flag: no _guard keys, guard behaviour exactly as before."""
    F._write_rows(tmp_path, n_groups=4, pos_spans=True)
    RR._run(tmp_path, monkeypatch, F.FLAGS + ["--neg-mask-spans"])
    evs = [json.loads(x) for x in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    assert not any(k.endswith("_guard") and k != "val_guard" for x in evs for k in x)
    assert all(x.get("val_guard") is None for x in evs if x["event"] == "start")
    assert json.loads((tmp_path / "run" / "run.json").read_text())["val_guard"] is None
