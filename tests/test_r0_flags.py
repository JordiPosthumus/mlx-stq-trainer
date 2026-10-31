"""Round-0 14:20 edits through tools/r0_train.main() on the linear fake model of test_r0_gaw: grouped rows format
(pos + 1-3 negs) with every loader assert; --neg-row-hinge / --pos-anchor / --neg-code-span against an independent
numpy reference; planted defects (hinge never applied, anchor sign flipped, code span ignored) go red; and with the
flags OFF the trajectory is bit-identical to section 2 (gaw_token_scale). CPU, seconds."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

import test_r0_gaw as G
from exl3_mlx import stqtrain as T

R0 = G.R0


def _write_rows(tmp, n_groups=3, seed=1, negs=(2, 1, 3), break_=None, entry_kw=None, pos_spans=False):
    g = np.random.default_rng(seed)
    rows, meta, ents = [], [], tmp / "entries"
    ents.mkdir(exist_ok=True)
    i = 0
    for grp in range(n_groups):
        for j in range(1 + negs[grp % len(negs)]):
            role = "pos" if j == 0 else "neg"
            ids = g.integers(2, 1000, 40 + i).tolist()
            n = len(ids) - 20
            w = float(g.uniform(0.5, 1.5)) * (1 if role == "pos" else -1)
            m = {"task": f"t{grp}", "group": grp, "role": role, "weight": w, "tokens": n,
                 "code_span": ([2, n - 2] if pos_spans else None) if role == "pos" else [3, n - 4],
                 "neg_mask_spans": None if role == "pos" else [[3, 8], [12, n - 6]],
                 "neg_class": None if role == "pos" else ("compile_error" if j % 2 else "incorrect"),
                 "format_clean": True}
            rows.append({"input_ids": ids, "loss_start": 20})
            meta.append(m)
            G.write_entry(ents / f"e{i}", ids, **((entry_kw or {}).get(i, {})))
            i += 1
    if break_:
        break_(rows, meta)
    for name in ("train", "val"):
        p = tmp / f"{name}.rows.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        Path(str(p) + ".meta.json").write_text(json.dumps(meta))
    (tmp / "summary.json").write_text(json.dumps({"sha256": hashlib.sha256((tmp / "train.rows.jsonl").read_bytes()).hexdigest()}))
    (tmp / "bi.json").write_text(json.dumps({"base_identity": {}}))
    return rows, meta


def _run(tmp, mp, flags=(), steps=3, gps=2, patch=None):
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
            str(2 * G.RANK), "--groups-per-step", str(gps), "--max-steps", str(steps), "--max-epochs", "3",
            "--eval-every", "100", "--lr", "1e-1", "--producer", "dsv41-cpu", *flags]
    mp.setattr(R0.sys, "argv", argv)
    R0.main()
    return T.load_tensors(out / "ckpt" / f"step-{steps:06d}" / "adapter" / "adapter.safetensors")


def _reference(rows, meta, steps, gps, hinge=None, anchor=None, anchor_w=1.0, span=False, lr=1e-1, scale=2.0,
               mspan=False):
    fm = G.FakeModel("x")
    P = T.lora_to_tensors(T.init_lora(fm.weights, G.LAYERS, G.SITES, G.RANK, 1031))
    keys = sorted(P)
    rr = [{"i": i, "input_ids": r["input_ids"], "loss_start": r["loss_start"], "weight": m["weight"],
           "group": m["group"], "span": m["code_span"], "mspans": m.get("neg_mask_spans")}
          for i, (r, m) in enumerate(zip(rows, meta))]
    shapes = {k: P[k].shape for k in keys}
    refs = [G.FakeModel.feats(r, keys, shapes)[0] for r in rr]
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
    for chunk in order[:steps]:
        acc = None
        for r in [x for g in chunk for x in g]:
            base, F = G.FakeModel.feats(r, keys, shapes)
            logp = base + np.float32(scale) * sum(np.tensordot(F[k], P[k], axes=P[k].ndim) for k in G.lin(keys)).astype(np.float32)
            n = logp.size
            delta = logp.astype(np.float64) - refs[r["i"]].astype(np.float64)
            sel = np.zeros(n, bool)
            if r["weight"] < 0 and mspan:
                for a, b in r["mspans"]:
                    sel[a:b] = True
            elif r["weight"] < 0 and span:
                sel[r["span"][0]:r["span"][1]] = True
            else:
                sel[:] = True
            if r["weight"] > 0:
                mask = (delta < math.log(2)) & sel
            else:
                mask = (delta > math.log(0.8)) & sel
                if hinge is not None and not delta[sel].mean() > -hinge:
                    mask[:] = False
            cot = np.float32(r["weight"]) * mask.astype(np.float32) / np.float32(2048.0)
            if r["weight"] > 0 and anchor is not None:
                if (refs[r["i"]].astype(np.float64).mean() - anchor) - logp.astype(np.float64).mean() > 0:
                    cot = (cot + np.float32(anchor_w / n)).astype(np.float32)
            g = {k: (-np.float32(scale) * np.tensordot(cot.astype(np.float32), F[k], axes=1)).astype(np.float32)
                 if k in G.lin(keys) else np.zeros_like(P[k]) for k in keys}
            acc = g if acc is None else {k: (acc[k] + g[k]).astype(np.float32) for k in keys}
        g = {k: (acc[k] / np.float32(len(chunk))).astype(np.float32) for k in keys}
        tot = math.sqrt(sum(float(np.sum(g[k] * g[k], dtype=np.float32)) for k in keys))
        sc = min(1.0 / (tot + 1e-6), 1.0)
        if sc < 1:
            g = {k: (g[k] * np.float32(sc)).astype(np.float32) for k in keys}
        t += 1
        c1 = np.float32(lr) / (np.float32(1) - np.float32(0.9) ** np.float32(t))
        c2 = np.float32(1) / np.sqrt(np.float32(1) - np.float32(0.999) ** np.float32(t))
        for k in keys:
            m_[k] = (m_[k] * np.float32(0.9) + np.float32(0.1) * g[k]).astype(np.float32)
            v_[k] = (v_[k] * np.float32(0.999) + np.float32(1 - 0.999) * g[k] * g[k]).astype(np.float32)
            P[k] = (P[k] - (c1 * m_[k]) / (np.sqrt(v_[k]) * c2 + np.float32(1e-8))).astype(np.float32)
    return P


FLAGS = ["--neg-row-hinge", "0.025", "--pos-anchor", "0.01", "--pos-anchor-weight", "1.0", "--neg-code-span"]


def test_flags_off_bit_identical_to_section2(tmp_path, monkeypatch):
    rows, meta = _write_rows(tmp_path)
    got = _run(tmp_path, monkeypatch)
    ref = _reference(rows, meta, 3, 2)
    assert G._close(got, ref)


def test_flags_on_match_reference(tmp_path, monkeypatch):
    rows, meta = _write_rows(tmp_path)
    got = _run(tmp_path, monkeypatch, FLAGS)
    ref = _reference(rows, meta, 3, 2, hinge=0.025, anchor=0.01, span=True)
    off = _reference(rows, meta, 3, 2)
    assert not G._close(off, ref), "flags must change this trajectory, or the test is vacuous"
    assert G._close(got, ref)


DEFECTS = {
    "hinge_never_applied": lambda mp: mp.setattr(T.R0TokenScale, "__init__", (lambda orig: lambda self, w, r, **k: orig(self, w, r, **{**k, "neg_row_hinge": None}))(T.R0TokenScale.__init__)),
    "anchor_sign_flipped": lambda mp: mp.setattr(T.R0TokenScale, "__init__", (lambda orig: lambda self, w, r, **k: orig(self, w, r, **{**k, "anchor_w": -k.get("anchor_w", 1.0)}))(T.R0TokenScale.__init__)),
    "code_span_ignored": lambda mp: mp.setattr(T.R0TokenScale, "__init__", (lambda orig: lambda self, w, r, **k: orig(self, w, r, **{**k, "code_span": None}))(T.R0TokenScale.__init__)),
}


@pytest.mark.parametrize("defect", sorted(DEFECTS))
def test_flag_defects_go_red(tmp_path, monkeypatch, defect):
    rows, meta = _write_rows(tmp_path)
    try:
        got = _run(tmp_path, monkeypatch, FLAGS, patch=DEFECTS[defect])
    except SystemExit as e:  # a guard stopping the run is also a detection (anchor_sign_flipped -> displacement)
        assert "displacement" in str(e) or "divergence" in str(e), e
        return
    assert not G._close(got, _reference(rows, meta, 3, 2, hinge=0.025, anchor=0.01, span=True)), defect


def test_flags_are_active_in_this_fixture(tmp_path, monkeypatch):
    """Each flag must actually fire on the fixture's trajectory (else its defect test proves nothing)."""
    rows, meta = _write_rows(tmp_path)
    _run(tmp_path, monkeypatch, FLAGS)
    recs = [json.loads(l) for l in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    steps = [r for r in recs if r.get("event") == "step"]
    assert sum(r["neg_rows_hinged_off"] for r in steps) > 0
    assert sum(r["pos_rows_anchor_active"] for r in steps) > 0


BREAKS = {
    "neg_ends_with_eos": lambda rows, meta: rows[1]["input_ids"].__setitem__(-1, 1),
    "span_out_of_range": lambda rows, meta: meta[1].__setitem__("code_span", [0, 10 ** 6]),
    "tokens_mismatch": lambda rows, meta: meta[0].__setitem__("tokens", 1),
    "sign_vs_role": lambda rows, meta: meta[1].__setitem__("weight", 0.5),
    "group_without_pos": lambda rows, meta: meta[0].__setitem__("role", "neg") or meta[0].__setitem__("weight", -1.0),
}


@pytest.mark.parametrize("brk", sorted(BREAKS))
def test_loader_asserts(tmp_path, monkeypatch, brk):
    _write_rows(tmp_path, break_=BREAKS[brk])
    with pytest.raises(SystemExit):
        _run(tmp_path, monkeypatch)


def test_loader_rows_sha_must_match_summary(tmp_path, monkeypatch):
    _write_rows(tmp_path)
    (tmp_path / "summary.json").write_text(json.dumps({"sha256": "0" * 64}))
    with pytest.raises(SystemExit):
        _run(tmp_path, monkeypatch)


ENTRY_BREAKS = {"mixed_producer": {2: {"producer": "dsv41-cuda"}}, "mixed_binding": {1: {"binding": "c" * 64}},
                "state_sha_mismatch": {3: {"corrupt": True}}}


@pytest.mark.parametrize("brk", sorted(ENTRY_BREAKS))
def test_entry_receipts_refused(tmp_path, monkeypatch, brk):
    """Round 0 reads ONE producer (dsv41-cpu) and one binding, and sha-checks every synced state file."""
    _write_rows(tmp_path, entry_kw=ENTRY_BREAKS[brk])
    with pytest.raises(ValueError):
        _run(tmp_path, monkeypatch)


def test_producer_required_for_runs(tmp_path, monkeypatch):
    _write_rows(tmp_path)
    mp = monkeypatch
    mp.setattr(T, "Model", G.FakeModel)
    mp.setattr(R0, "require_tier_a", lambda: {"fake": True})
    mp.setattr(R0.benchlib, "environment", lambda tree: {})
    mp.setattr(R0.sys, "argv", ["r0_train.py", "--pack", "x", "--entries", str(tmp_path / "entries"), "--data",
                                str(tmp_path / "train.rows.jsonl"), "--val", str(tmp_path / "val.rows.jsonl"),
                                "--base-identity", str(tmp_path / "bi.json"), "--out", str(tmp_path / "run"),
                                "--sites", ",".join(G.SITES), "--rank", str(G.RANK)])
    with pytest.raises(SystemExit):
        R0.main()
