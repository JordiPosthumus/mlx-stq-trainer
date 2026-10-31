"""--ref-dir reuse rule through main() (round-0 agent's pre-registration condition): a precomputed scale-0 reference is
reused ONLY with a parseable sidecar of the same chip class AND the same entry sha AND the right length/dtype/finite
values; anything else is recomputed. A reused reference equals the recompute, so the trajectory is unchanged."""
import json
import shutil

import numpy as np
import pytest

import test_r0_flags as F
import test_r0_gaw as G
from exl3_mlx import stqtrain as T

R0 = G.R0
CHIP = "Apple M5 Pro"


def _refdir(tmp, rows, chip=CHIP, mutate=None):
    d = tmp / "refdir"
    d.mkdir()
    fm = G.FakeModel("x")
    lora = T.init_lora(fm.weights, G.LAYERS, G.SITES, G.RANK, 1031)
    for i, r in enumerate(rows):
        row = {"i": i, "input_ids": r["input_ids"], "loss_start": r["loss_start"]}
        rid = R0.row_id(row)
        np.save(d / f"{rid}.npy", fm.logprob(row, lora, 0.0).astype(np.float32))
        esha = json.loads((tmp / "entries" / f"e{i}" / "entry.json").read_text())["sha256"]
        side = {"row_id": rid, "chip": chip, "entry_sha256": esha}
        (d / f"{rid}.json").write_text(json.dumps(side))
        if mutate:
            mutate(d, rid, i)
    return d


def _run(tmp, mp, extra=()):
    mp.setattr(T, "Model", G.FakeModel)
    mp.setattr(R0, "require_tier_a", lambda: {"fake": True})
    mp.setattr(R0.benchlib, "environment", lambda tree: {"device": {"device_name": CHIP}})
    G.FakeModel.calls_ref = 0
    out = tmp / "run"
    if out.exists():
        shutil.rmtree(out)
    mp.setattr(R0.sys, "argv", ["r0_train.py", "--pack", "x", "--entries", str(tmp / "entries"), "--data",
                                str(tmp / "train.rows.jsonl"), "--val", str(tmp / "val.rows.jsonl"), "--summary",
                                str(tmp / "summary.json"), "--base-identity", str(tmp / "bi.json"), "--out", str(out),
                                "--sites", ",".join(G.SITES), "--rank", str(G.RANK), "--groups-per-step", "2",
                                "--max-steps", "2", "--max-epochs", "2", "--producer", "dsv41-cpu", "--lr", "1e-1",
                                *F.FLAGS, *extra])
    R0.main()
    start = [json.loads(l) for l in (out / "log.jsonl").read_text().splitlines() if '"reference_cached"' in l][0]
    params = T.load_tensors(out / "ckpt" / "step-000002" / "adapter" / "adapter.safetensors")
    return start["reused_from_ref_dir"], G.FakeModel.calls_ref, params


def test_a_matching_sidecar_reuses_and_equals_recompute(tmp_path, monkeypatch):
    rows, _ = F._write_rows(tmp_path, pos_spans=True)
    _, calls0, p0 = _run(tmp_path, monkeypatch)  # baseline: computed here
    d = _refdir(tmp_path, rows)
    reused, calls, p1 = _run(tmp_path, monkeypatch, ["--ref-dir", str(d)])
    assert reused == len(rows) and calls == 0 and calls0 == len(rows)
    assert all((p0[k] == p1[k]).all() for k in p0), "a reused reference must give the recompute's trajectory"


@pytest.mark.parametrize("case", ["chip", "entry_sha", "missing_sidecar", "corrupt_sidecar", "wrong_length", "nan"])
def test_bcd_any_mismatch_recomputes(tmp_path, monkeypatch, case):
    rows, _ = F._write_rows(tmp_path, pos_spans=True)

    def mutate(d, rid, i):
        if i != 1:
            return
        side = d / f"{rid}.json"
        if case == "entry_sha":
            side.write_text(json.dumps({**json.loads(side.read_text()), "entry_sha256": "0" * 64}))
        elif case == "missing_sidecar":
            side.unlink()
        elif case == "corrupt_sidecar":
            side.write_text("{not json")
        elif case == "wrong_length":
            np.save(d / f"{rid}.npy", np.zeros(3, np.float32))
        elif case == "nan":
            a = np.load(d / f"{rid}.npy")
            a[0] = np.nan
            np.save(d / f"{rid}.npy", a)
    d = _refdir(tmp_path, rows, chip="Apple M4 Pro" if case == "chip" else CHIP, mutate=mutate)
    reused, calls, _ = _run(tmp_path, monkeypatch, ["--ref-dir", str(d)])
    want_recomputed = len(rows) if case == "chip" else 1
    assert calls == want_recomputed and reused == len(rows) - want_recomputed
