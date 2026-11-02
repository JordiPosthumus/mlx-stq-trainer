"""PLAN_C1_DOSE2 (CPU, the linear fake model through main(), the --round0b offline path):
  - --calibrate-train-only never opens the val file and never forwards a held-out or val row; it writes rho14 against
    an arm-A offline.json, keeps the final checkpoint and records its adapter sha
  - B1: train-only and normal mode give BITWISE equal B after step 2 and equal per-step grad norms
  - --heldout-eval-only asserts the adapter sha and reads train + held-out with the saved checkpoint"""
import json
import shutil
from pathlib import Path

import pytest
from safetensors.numpy import load_file

import test_r0_gaw as G
import test_r0b_driver as D

R0 = D.R0


def _setup(tmp):
    argv, shas = D._r0b_fixture(tmp)
    meta = json.loads((tmp / "round0.rows.jsonl.meta.json").read_text())
    meta = meta["rows"] if isinstance(meta, dict) else meta
    task = {m["group"]: m["task"] for m in meta}
    (tmp / "groups.txt").write_text("".join(f"{g}\t{task[g]}\n" for g in (0, 1, 2, 3)))
    (tmp / "heldout.txt").write_text("".join(f"{g}\t{task[g]}\n" for g in (4, 5)))
    held_tasks = {task[4], task[5]}
    argv = argv + ["--offline-groups", str(tmp / "groups.txt"), "--offline-heldout", str(tmp / "heldout.txt")]
    return argv, shas, held_tasks


def _with_out(argv, out):
    a = list(argv)
    a[a.index("--out") + 1] = str(out)
    return a


def _recorder(seen):
    orig_lp, orig_rg = G.FakeModel.logprob, G.FakeModel.row_grads

    def lp(self, row, lora, scale):
        seen.append(row.get("task"))
        return orig_lp(self, row, lora, scale)

    def rg(self, row, lora, scale, fn):
        seen.append(row.get("task"))
        return orig_rg(self, row, lora, scale, fn)
    return lp, rg


def test_train_only_never_touches_heldout_or_val_and_records_rho14(tmp_path, monkeypatch):
    argv, shas, held = _setup(tmp_path)
    D._main(monkeypatch, _with_out(argv, tmp_path / "armA"), patch=lambda mp: mp.setattr(R0, "ROUND0B_SHA", shas))
    assert (tmp_path / "armA" / "offline.json").exists()
    seen = []
    lp, rg = _recorder(seen)
    val_path = str(tmp_path / "round0-val.rows.jsonl")
    orig_load = R0.load_groups

    def load_guard(path, *x, **k):
        assert str(path) != val_path, "the val file was opened in train-only mode"
        return orig_load(path, *x, **k)

    def patch(mp):
        mp.setattr(R0, "ROUND0B_SHA", shas)
        mp.setattr(G.FakeModel, "logprob", lp)
        mp.setattr(G.FakeModel, "row_grads", rg)
        mp.setattr(R0, "load_groups", load_guard)
    out = tmp_path / "cal"
    D._main(monkeypatch, _with_out(argv, out) + ["--calibrate-train-only", str(tmp_path / "armA")], patch=patch)
    assert seen and not (set(seen) & held) and all(t is not None for t in seen)
    val_tasks = {json.loads(l)["task"] if "task" in json.loads(l) else None
                 for l in (tmp_path / "round0-val.rows.jsonl").read_text().splitlines() if l.strip()}
    cal = json.loads((out / "calibrate14.json").read_text())
    assert cal["rho14"] > 0 and cal["step"] == 2
    f = Path(cal["ckpt"]) / "adapter" / "adapter.safetensors"
    assert f.exists() and R0.T.file_sha256(f) == cal["adapter_sha256"]
    assert not (out / "offline.json").exists()


def test_b1_train_only_equals_normal_mode_bitwise(tmp_path, monkeypatch):
    argv, shas, _ = _setup(tmp_path)
    p = lambda mp: mp.setattr(R0, "ROUND0B_SHA", shas)  # noqa: E731
    D._main(monkeypatch, _with_out(argv, tmp_path / "normal"), patch=p)
    D._main(monkeypatch, _with_out(argv, tmp_path / "tonly") + ["--calibrate-train-only", str(tmp_path / "normal")],
            patch=p)
    a = load_file(str(tmp_path / "normal/ckpt/step-000002/adapter/adapter.safetensors"))
    b = load_file(str(tmp_path / "tonly/ckpt/step-000002/adapter/adapter.safetensors"))
    assert sorted(a) == sorted(b) and all(a[k].tobytes() == b[k].tobytes() for k in a)
    gn = lambda d: [e["grad_norm"] for e in D._log(tmp_path / d) if e["event"] == "step"]  # noqa: E731
    assert gn("normal") == gn("tonly") and len(gn("normal")) == 2
    cal = json.loads((tmp_path / "tonly/calibrate14.json").read_text())
    assert cal["rho14"] == 1.0  # same state, same rows, same metric -> exactly arm "A"'s value


def test_heldout_eval_only_checks_sha_and_reads(tmp_path, monkeypatch):
    argv, shas, held = _setup(tmp_path)
    p = lambda mp: mp.setattr(R0, "ROUND0B_SHA", shas)  # noqa: E731
    D._main(monkeypatch, _with_out(argv, tmp_path / "armA"), patch=p)
    D._main(monkeypatch, _with_out(argv, tmp_path / "cal") + ["--calibrate-train-only", str(tmp_path / "armA")], patch=p)
    rec = tmp_path / "cal" / "calibrate14.json"
    D._main(monkeypatch, _with_out(argv, tmp_path / "ev") + ["--heldout-eval-only", str(rec)], patch=p)
    off = json.loads((tmp_path / "ev" / "offline.json").read_text())
    ref = json.loads((tmp_path / "armA" / "offline.json").read_text())
    assert {r["task"] for r in off["heldout_rows"]} == held
    assert off["train_true"]["D"] == ref["train_true"]["D"]  # deterministic: the saved ckpt == arm A's end state
    bad = json.loads(rec.read_text())
    bad["adapter_sha256"] = "0" * 64
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="adapter sha"):
        D._main(monkeypatch, _with_out(argv, tmp_path / "ev2") + ["--heldout-eval-only", str(tmp_path / "bad.json")],
                patch=p)
