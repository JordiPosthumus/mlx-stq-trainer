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


@pytest.mark.parametrize("drop", ["--summary", "--groups-per-step", "--delivery-pos-min", "--producer"])
def test_round0_preset_refuses(tmp_path, monkeypatch, drop):
    F._write_rows(tmp_path, pos_spans=True)
    extra = ["--round0", "--delivery-pos-min", "0.02", "--delivery-neg-max", "-0.015", "--undosed-max", "0.005"]
    mp = monkeypatch
    mp.setattr(T, "Model", G.FakeModel)
    mp.setattr(R0, "require_tier_a", lambda: {"fake": True})
    mp.setattr(R0.benchlib, "environment", lambda tree: {})
    argv = ["r0_train.py", "--pack", "x", "--entries", str(tmp_path / "entries"), "--data",
            str(tmp_path / "train.rows.jsonl"), "--val", str(tmp_path / "val.rows.jsonl"), "--summary",
            str(tmp_path / "summary.json"), "--base-identity", str(tmp_path / "bi.json"), "--out", str(tmp_path / "r"),
            "--sites", ",".join(G.SITES), "--rank", str(G.RANK), "--groups-per-step", "2", "--producer", "dsv41-cpu",
            *extra]
    i = argv.index(drop)
    argv = argv[:i] + argv[i + 2:]
    mp.setattr(R0.sys, "argv", argv)
    with pytest.raises(SystemExit):
        R0.main()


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
