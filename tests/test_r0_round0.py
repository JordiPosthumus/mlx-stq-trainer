"""REVIEW_ROUND0_REBUILD fixes through tools/r0_train.main() (fake linear model of test_r0_gaw):
F1 delivery = one pass at the judged weights, same span for pos and neg: a never-updated run (lr 0) reads 'undosed',
an over-fit run reads 'delivered'; F6 --round0 refuses without its pre-registered pieces; --neg-mask-spans matches the
reference and a 'mask spans ignored' defect goes red; and the real regime (one pass, lr 1e-4) shows the hinge/anchor are
one-shot brakes that do not fire (so per-step zeros must not be read as 'the brakes were not needed')."""
import json

import pytest

import test_r0_flags as F
import test_r0_gaw as G
from exl3_mlx import stqtrain as T

R0 = G.R0
MASK_FLAGS = F.FLAGS + ["--neg-mask-spans"]


def _run(tmp, mp, extra, steps=None, gps=2, lr="1e-1", epochs="1", patch=None):
    mp.setattr(T, "Model", G.FakeModel)
    mp.setattr(R0, "require_tier_a", lambda: {"fake": True})
    mp.setattr(R0.benchlib, "environment", lambda tree: {})
    G.FakeModel.calls_ref = 0
    if patch:
        patch(mp)
    out = tmp / "run"
    argv = ["r0_train.py", "--pack", "x", "--entries", str(tmp / "entries"), "--data", str(tmp / "train.rows.jsonl"),
            "--val", str(tmp / "val.rows.jsonl"), "--summary", str(tmp / "summary.json"), "--base-identity",
            str(tmp / "bi.json"), "--out", str(out), "--sites", ",".join(G.SITES), "--rank", str(G.RANK), "--alpha",
            str(2 * G.RANK), "--groups-per-step", str(gps), "--max-epochs", epochs, "--lr", lr,
            "--producer", "dsv41-cpu", "--displacement-every", "0", *extra]
    if steps:
        argv += ["--max-steps", str(steps)]
    mp.setattr(R0.sys, "argv", argv)
    R0.main()
    return out


def _delivery(out):
    return json.loads((out / "delivery.json").read_text())


def test_delivery_undosed_when_never_updated(tmp_path, monkeypatch):
    F._write_rows(tmp_path, pos_spans=True)
    out = _run(tmp_path, monkeypatch, MASK_FLAGS, lr="0")
    d = _delivery(out)
    assert d["state"] == "undosed" and abs(d["dbar_pos_code"]) < 1e-6 and abs(d["dbar_neg_code"]) < 1e-6


def test_delivery_delivered_when_overfit(tmp_path, monkeypatch):
    F._write_rows(tmp_path, n_groups=2, negs=(1,), pos_spans=True)
    out = _run(tmp_path, monkeypatch, ["--delivery-pos-min", "0.002", "--delivery-neg-max", "-0.002"], gps=1, lr="5e-2",
               epochs="1")
    d = _delivery(out)
    assert d["state"] == "delivered", d
    assert d["groups"] == 2 and len(d["rows"]) == 4  # every training row measured once, at the judged weights


def test_delivery_uses_same_span_for_pos_and_neg(tmp_path, monkeypatch):
    F._write_rows(tmp_path, pos_spans=True)
    d = _delivery(_run(tmp_path, monkeypatch, MASK_FLAGS))
    assert all(r["dbar_code"] is not None for r in d["rows"]), "positives need a code-span delta too"


def _round0_argv(tmp, extra=()):
    vb = json.loads(next((tmp / "entries").iterdir()).joinpath("entry.json").read_text())["binding_sha256"]
    (tmp / "guard.txt").write_text("# twin-free val tasks (fixture)\nt0\nt1\n")  # --val-guard-tasks (S1)
    return ["r0_train.py", "--pack", "x", "--entries", str(tmp / "entries"), "--data", str(tmp / "train.rows.jsonl"),
            "--val", str(tmp / "val.rows.jsonl"), "--summary", str(tmp / "summary.json"), "--base-identity",
            str(tmp / "bi.json"), "--out", str(tmp / "r"), "--sites", ",".join(G.SITES), "--rank", str(G.RANK),
            "--producer", "dsv41-cpu", "--val-binding", vb, "--delivery-span", "trained", "--round0", "--max-epochs",
            "1", "--val-guard-tasks", str(tmp / "guard.txt"), *extra]


def _main(mp, argv):
    mp.setattr(T, "Model", G.FakeModel)
    mp.setattr(R0, "require_tier_a", lambda: {"fake": True})
    mp.setattr(R0.benchlib, "environment", lambda tree: {})
    mp.setattr(R0.sys, "argv", argv)
    R0.main()


def test_round0_preset_valid_run(tmp_path, monkeypatch):
    F._write_rows(tmp_path, n_groups=4, pos_spans=True)
    _main(monkeypatch, _round0_argv(tmp_path))
    start = json.loads((tmp_path / "r" / "log.jsonl").read_text().splitlines()[0])
    assert start["flags"]["groups_per_step"] == 4 and start["flags"]["neg_mask_spans"] and start["flags"]["round0"]
    assert (tmp_path / "r" / "JUDGED").exists() and (tmp_path / "r" / "delivery.json").exists()
    assert json.loads((tmp_path / "r" / "delivery.json").read_text())["decided_on"] == "trained"
    args = json.loads((tmp_path / "r" / "run.json").read_text())["args"]
    assert args["displacement_every"] == 8  # PLAN_ROUND0 section 3 AMENDMENT: filled by --round0 when not given


MUTATIONS = {
    "no_summary": ("drop", "--summary"), "no_val_binding": ("drop", "--val-binding"),
    "no_delivery_span": ("drop", "--delivery-span"), "no_producer": ("drop", "--producer"),
    "no_val_guard_tasks": ("drop", "--val-guard-tasks"),  # S1: the twin-free subset guard is required
    "gps_8": ("add", ["--groups-per-step", "8"]), "hinge_0.05": ("add", ["--neg-row-hinge", "0.05"]),
    "anchor_0.02": ("add", ["--pos-anchor", "0.02"]), "anchor_w_2": ("add", ["--pos-anchor-weight", "2.0"]),
    "pos_min": ("add", ["--delivery-pos-min", "0.03"]), "neg_max": ("add", ["--delivery-neg-max", "-0.01"]),
    "undosed": ("add", ["--undosed-max", "0.01"]), "displacement_2": ("add", ["--displacement-every", "2"]),
    "displacement_4": ("add", ["--displacement-every", "4"]),  # the old value is refused after the amendment
    "wrong_val_binding": ("val", "f" * 64),
}


@pytest.mark.parametrize("mut", sorted(MUTATIONS))
def test_round0_preset_refuses(tmp_path, monkeypatch, mut):
    F._write_rows(tmp_path, n_groups=4, pos_spans=True)
    kind, x = MUTATIONS[mut]
    argv = _round0_argv(tmp_path)
    if kind == "drop":
        i = argv.index(x)
        argv = argv[:i] + argv[i + 2:]
    elif kind == "add":
        argv += x
    else:
        argv[argv.index("--val-binding") + 1] = x
    with pytest.raises((SystemExit, ValueError)):
        _main(monkeypatch, argv)


def test_round0_named_data_refused_without_preset(tmp_path, monkeypatch):
    F._write_rows(tmp_path, pos_spans=True)
    (tmp_path / "train.rows.jsonl").rename(tmp_path / "round0.rows.jsonl")
    with pytest.raises(SystemExit):
        _run(tmp_path, monkeypatch, MASK_FLAGS) if False else _main(monkeypatch, [
            "r0_train.py", "--pack", "x", "--entries", str(tmp_path / "entries"), "--data",
            str(tmp_path / "round0.rows.jsonl"), "--val", str(tmp_path / "val.rows.jsonl"), "--base-identity",
            str(tmp_path / "bi.json"), "--out", str(tmp_path / "r"), "--producer", "dsv41-cpu"])


def test_aborted_run_judges_and_exports_nothing(tmp_path, monkeypatch):
    """N2: a displacement abort (anchor sign flipped pushes positives down) at the end-of-epoch eval must not write
    JUDGED, export/ or a judged delivery.json; it writes ABORTED."""
    F._write_rows(tmp_path, n_groups=8, pos_spans=True)
    monkeypatch.setattr(T.R0TokenScale, "__init__", (lambda orig: lambda self, w, r, **k: orig(
        self, w, r, **{**k, "anchor_w": -50.0, "pos_anchor": -10.0}))(T.R0TokenScale.__init__))
    with pytest.raises(SystemExit) as e:
        _main(monkeypatch, _round0_argv(tmp_path, ["--lr", "1.0"]))
    assert "displacement" in str(e.value)
    r = tmp_path / "r"
    assert (r / "ABORTED").exists() and not (r / "JUDGED").exists() and not (r / "export").exists()
    assert not (r / "delivery.json").exists()


def test_delivery_reports_trained_span(tmp_path, monkeypatch):
    """N1: every row reports dbar on its trained span (compile negatives: the error-line mask spans) next to the code
    and full spans; the pre-registered --delivery-span decides."""
    F._write_rows(tmp_path, n_groups=4, pos_spans=True)
    _main(monkeypatch, _round0_argv(tmp_path, ["--lr", "1e-1"]))
    d = json.loads((tmp_path / "r" / "delivery.json").read_text())
    rows = d["rows"]
    assert all({"dbar_code", "dbar_trained", "dbar_full"} <= set(x) for x in rows)
    negs = [x for x in rows if x["role"] == "neg"]
    assert any(abs(x["dbar_trained"] - x["dbar_code"]) > 1e-9 for x in negs), "mask spans != code span here"
    pos = [x for x in rows if x["role"] == "pos"]
    assert all(abs(x["dbar_trained"] - x["dbar_full"]) < 1e-12 for x in pos)  # positives train the full span


def test_round0_preset_refuses_positives_without_code_span(tmp_path, monkeypatch):
    F._write_rows(tmp_path, pos_spans=False)
    with pytest.raises(SystemExit):
        _run(tmp_path, monkeypatch, ["--round0", "--delivery-pos-min", "0.02", "--delivery-neg-max", "-0.015",
                                     "--undosed-max", "0.005"])


def test_mask_spans_match_reference_and_ignored_goes_red(tmp_path, monkeypatch):
    rows, meta = F._write_rows(tmp_path, pos_spans=True)
    out = _run(tmp_path, monkeypatch, MASK_FLAGS, steps=3, epochs="3")
    got = T.load_tensors(out / "ckpt" / "step-000003" / "adapter" / "adapter.safetensors")
    ref = F._reference(rows, meta, 3, 2, hinge=0.025, anchor=0.01, span=True, mspan=True)
    assert G._close(got, ref)
    assert not G._close(F._reference(rows, meta, 3, 2, hinge=0.025, anchor=0.01, span=True), ref), "vacuous"


def test_mask_spans_ignored_defect_goes_red(tmp_path, monkeypatch):
    rows, meta = F._write_rows(tmp_path, pos_spans=True)
    patch = lambda mp: mp.setattr(T.R0TokenScale, "__init__", (lambda orig: lambda self, w, r, **k: orig(
        self, w, r, **{**k, "spans": None}))(T.R0TokenScale.__init__))
    out = _run(tmp_path, monkeypatch, MASK_FLAGS, steps=3, epochs="3", patch=patch)
    got = T.load_tensors(out / "ckpt" / "step-000003" / "adapter" / "adapter.safetensors")
    assert not G._close(got, F._reference(rows, meta, 3, 2, hinge=0.025, anchor=0.01, span=True, mspan=True))


def test_mask_spans_loader_assert(tmp_path, monkeypatch):
    F._write_rows(tmp_path, pos_spans=True, break_=lambda rows, meta: meta[1].__setitem__("neg_mask_spans", [[0, 2]]))
    with pytest.raises(SystemExit):
        _run(tmp_path, monkeypatch, MASK_FLAGS)


def test_real_regime_brakes_are_one_shot(tmp_path, monkeypatch):
    """One pass (each row seen once), lr 1e-4: the hinge and the anchor never fire. Logged zeros are a property of the
    regime, not evidence that the brakes were unnecessary (REVIEW_ROUND0_REBUILD F2)."""
    F._write_rows(tmp_path, n_groups=6, pos_spans=True)
    out = _run(tmp_path, monkeypatch, MASK_FLAGS, gps=2, lr="1e-4", epochs="1")
    steps = [json.loads(l) for l in (out / "log.jsonl").read_text().splitlines() if '"event": "step"' in l]
    assert len(steps) == 3
    assert sum(s["neg_rows_hinged_off"] for s in steps) == 0 and sum(s["pos_rows_anchor_active"] for s in steps) == 0
    assert all("neg_by_class" in s and s["train_pos_dbar_preupdate"] is not None for s in steps)


def test_rows_per_pass_same_trajectory(tmp_path, monkeypatch):
    """--rows-per-pass N (layer-major sub-batches) folds per-row grads in row order: same result as one row at a time."""
    rows, meta = F._write_rows(tmp_path, pos_spans=True)
    out1 = _run(tmp_path, monkeypatch, MASK_FLAGS, steps=3, epochs="3")
    a = T.load_tensors(out1 / "ckpt" / "step-000003" / "adapter" / "adapter.safetensors")
    import shutil
    shutil.rmtree(out1)
    out2 = _run(tmp_path, monkeypatch, MASK_FLAGS + ["--rows-per-pass", "3"], steps=3, epochs="3")
    b = T.load_tensors(out2 / "ckpt" / "step-000003" / "adapter" / "adapter.safetensors")
    assert all((a[k] == b[k]).all() for k in a)


def _start(out):
    return json.loads((out / "log.jsonl").read_text().splitlines()[0])


def _order(out):
    """task order of the rows as trained (the step log records groups in order via the delivery rows)."""
    return [r["task"] for r in json.loads((out / "delivery.json").read_text())["rows"]]


def test_data_seed_absent_is_file_order(tmp_path, monkeypatch):
    F._write_rows(tmp_path, n_groups=8, pos_spans=True)
    _main(monkeypatch, _round0_argv(tmp_path))
    st = _start(tmp_path / "r")
    assert st["data_order"] == {"data_seed": None, "order": "file"}
    tasks = _order(tmp_path / "r")
    assert [t for i, t in enumerate(tasks) if i == 0 or t != tasks[i - 1]] == [f"t{i}" for i in range(8)]


def test_data_seed_permutes_groups_deterministically(tmp_path, monkeypatch):
    import numpy as np
    F._write_rows(tmp_path, n_groups=8, pos_spans=True)
    _main(monkeypatch, _round0_argv(tmp_path, ["--data-seed", "1032", "--seed", "1032", "--init",
                                               str(tmp_path / "init1032.safetensors")]))
    st = _start(tmp_path / "r")
    perm = np.random.default_rng(1032).permutation(8)
    assert st["data_order"]["first_tasks"] == [f"t{k}" for k in perm[:5]] and st["seed"] == 1032
    rows = json.loads((tmp_path / "r" / "delivery.json").read_text())["rows"]
    groups = []
    for r in rows:
        if not groups or groups[-1][0]["task"] != r["task"]:
            groups.append([r])
        else:
            groups[-1].append(r)
    assert [g[0]["task"] for g in groups] == [f"t{k}" for k in perm]  # permuted, same multiset
    assert all(g[0]["role"] == "pos" and all(x["role"] == "neg" for x in g[1:]) for g in groups)  # intra-group order
    steps = [json.loads(l) for l in (tmp_path / "r" / "log.jsonl").read_text().splitlines() if '"event": "step"' in l]
    judged = [json.loads(l) for l in (tmp_path / "r" / "log.jsonl").read_text().splitlines()
              if '"event": "eval"' in l and '"judged": true' in l]
    assert len(steps) == 2 and judged and judged[0]["step"] == 2  # ceil(8 groups / 4): unchanged by the permutation


def test_init_seed_mismatch_refused(tmp_path, monkeypatch):
    F._write_rows(tmp_path, n_groups=4, pos_spans=True)
    init = str(tmp_path / "init.safetensors")
    _main(monkeypatch, _round0_argv(tmp_path, ["--init", init]))
    import shutil
    shutil.rmtree(tmp_path / "r")
    with pytest.raises(SystemExit):
        _main(monkeypatch, _round0_argv(tmp_path, ["--init", init, "--seed", "1032"]))


def test_sft_positive_only_groups_and_val_nll(tmp_path, monkeypatch):
    """Prefix-producer race support: --objective sft trains on positive-only groups; every eval reports val_nll."""
    F._write_rows(tmp_path, n_groups=4, negs=(0,), pos_spans=True)
    vdir = tmp_path / "v"
    vdir.mkdir()
    F._write_rows(vdir, n_groups=2, negs=(1,), pos_spans=True, seed=9)
    out = tmp_path / "race"
    _main(monkeypatch, ["r0_train.py", "--pack", "x", "--entries", f"{tmp_path / 'entries'},{vdir / 'entries'}",
                        "--data", str(tmp_path / "train.rows.jsonl"), "--val", str(vdir / "val.rows.jsonl"),
                        "--base-identity", str(tmp_path / "bi.json"), "--out", str(out), "--sites", ",".join(G.SITES),
                        "--rank", str(G.RANK), "--objective", "sft", "--groups-per-step", "2", "--max-steps", "2",
                        "--max-epochs", "1", "--producer", "dsv41-cpu", "--displacement-every", "0"])
    ev = [json.loads(l) for l in (out / "log.jsonl").read_text().splitlines() if '"event": "eval"' in l]
    assert ev and all("val_nll" in e and e["val_nll"] == e["val_nll"] for e in ev)


def test_gaw_still_refuses_positive_only_groups(tmp_path, monkeypatch):
    F._write_rows(tmp_path, n_groups=4, negs=(0,), pos_spans=True)
    with pytest.raises(SystemExit):
        _run(tmp_path, monkeypatch, [], steps=2, gps=2, epochs="1")
