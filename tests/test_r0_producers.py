"""Producer rules (coordinator 2026-10-31: the CPU spec differs across chip generations): the MEASUREMENT set (val)
must come from ONE producer + ONE binding (mixing refused, optional pin); TRAINING rows may come from a RECORDED list
of bindings (several hosts), anything outside it refused; the per-step producer mix is logged. Through main()."""
import hashlib
import json
from pathlib import Path

import pytest

import test_r0_flags as F
import test_r0_gaw as G
from exl3_mlx import stqtrain as T

R0 = G.R0
A, B, C = "a" * 64, "b" * 64, "c" * 64


def _write(tmp, train_bind, val_bind):
    """train: 2 groups (pos+neg) with per-row bindings; val: 1 task (pos+neg) with per-row bindings."""
    import numpy as np
    g = np.random.default_rng(3)
    ents = tmp / "entries"
    ents.mkdir()
    files = {}
    for name, binds in (("round0.rows.jsonl", train_bind), ("round0-val.rows.jsonl", val_bind)):
        rows, meta = [], []
        for i, bnd in enumerate(binds):
            role = "pos" if i % 2 == 0 else "neg"
            ids = g.integers(2, 1000, 40 + i + (100 if "val" in name else 0)).tolist()
            n = len(ids) - 20
            rows.append({"input_ids": ids, "loss_start": 20})
            tag = "v" if "val" in name else "t"
            meta.append({"task": f"{tag}{i // 2}", "group": i // 2, "role": role,
                         "weight": (0.0 if "val" in name else (1.0 if role == "pos" else -1.0)), "tokens": n,
                         "code_span": [2, n - 2], "neg_mask_spans": None if role == "pos" else [[3, n - 4]],
                         "neg_class": None if role == "pos" else "incorrect", "format_clean": True})
            G.write_entry(ents / f"{tag}{i}", ids, binding=bnd)
        p = tmp / name
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        Path(str(p) + ".meta.json").write_text(json.dumps(meta))
        files[name[len("round0"):]] = hashlib.sha256(p.read_bytes()).hexdigest()
    (tmp / "summary.json").write_text(json.dumps({"sha256": files}))
    (tmp / "bi.json").write_text(json.dumps({"base_identity": {}}))


def _run(tmp, mp, extra=()):
    mp.setattr(T, "Model", G.FakeModel)
    mp.setattr(R0, "require_tier_a", lambda: {"fake": True})
    mp.setattr(R0.benchlib, "environment", lambda tree: {})
    out = tmp / "run"
    (tmp / "guard.txt").write_text("v0\n")  # --val-guard-tasks (S1), required under --round0
    mp.setattr(R0.sys, "argv", ["r0_train.py", "--pack", "x", "--entries", str(tmp / "entries"), "--data",
                                str(tmp / "round0.rows.jsonl"), "--val", str(tmp / "round0-val.rows.jsonl"),
                                "--summary", str(tmp / "summary.json"), "--base-identity", str(tmp / "bi.json"),
                                "--out", str(out), "--sites", ",".join(G.SITES), "--rank", str(G.RANK),
                                "--max-epochs", "1", "--producer", "dsv41-cpu", "--round0", "--delivery-span", "code",
                                "--val-guard-tasks", str(tmp / "guard.txt"),
                                *(["--val-binding", A] if "--val-binding" not in extra else []), *extra])
    R0.main()
    return out


def _bindings(tmp, *bs):
    p = tmp / "train_bindings.json"
    p.write_text(json.dumps([{"producer": "dsv41-cpu", "binding_sha256": b} for b in bs]))
    return str(p)


def test_val_single_binding_and_recorded_training_mix_ok(tmp_path, monkeypatch):
    _write(tmp_path, train_bind=[A, A, B, B], val_bind=[A, A])
    out = _run(tmp_path, monkeypatch, ["--train-bindings", _bindings(tmp_path, A, B)])
    steps = [json.loads(l) for l in (out / "log.jsonl").read_text().splitlines() if '"event": "step"' in l]
    mix = steps[0]["producer_mix"]
    assert mix == {f"dsv41-cpu@{'a' * 12}": 2, f"dsv41-cpu@{'b' * 12}": 2}


def test_training_binding_not_recorded_refused(tmp_path, monkeypatch):
    _write(tmp_path, train_bind=[A, A, C, C], val_bind=[A, A])
    with pytest.raises(ValueError):
        _run(tmp_path, monkeypatch, ["--train-bindings", _bindings(tmp_path, A, B)])


def test_training_mix_refused_without_a_recorded_list(tmp_path, monkeypatch):
    _write(tmp_path, train_bind=[A, A, B, B], val_bind=[A, A])
    with pytest.raises(ValueError):
        _run(tmp_path, monkeypatch)  # default: training must match the val producer + binding


def test_val_mixing_refused_even_with_training_list(tmp_path, monkeypatch):
    _write(tmp_path, train_bind=[A, A, A, A], val_bind=[A, B])
    with pytest.raises(ValueError):
        _run(tmp_path, monkeypatch, ["--train-bindings", _bindings(tmp_path, A, B)])


def test_val_binding_pin(tmp_path, monkeypatch):
    _write(tmp_path, train_bind=[A, A, A, A], val_bind=[A, A])
    with pytest.raises(ValueError):
        _run(tmp_path, monkeypatch, ["--val-binding", B])
    _run(tmp_path, monkeypatch, ["--val-binding", A])


def test_duplicate_row_in_two_directories_refused(tmp_path, monkeypatch):
    _write(tmp_path, train_bind=[A, A, A, A], val_bind=[A, A])
    import shutil
    (tmp_path / "entries" / "dup").mkdir()
    shutil.copytree(tmp_path / "entries" / "t0", tmp_path / "entries" / "dup" / "t0")
    with pytest.raises(ValueError):
        _run(tmp_path, monkeypatch)
