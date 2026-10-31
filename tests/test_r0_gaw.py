"""Round-0 GAW objective + D19 step through tools/r0_train.main() (P11: the real driver, not only the step function),
on a fake model whose per-token log-probs are LINEAR in the LoRA params (logpi_rt = base_rt + scale * sum_k <F_rtk, P_k>),
so the exact trajectory is computable in numpy independently: masks from Delta = logpi - logpi_ref (ref = base, cached
once), per-token cotangent w m / C, left fold over rows, / pairs_per_step, spec clip 1.0, fp32 bias-corrected Adam.
(a) trainer == numpy reference; (c)+(7) planted defects go red: sign flip on negatives, masks never applied, per-row
length normalisation in place of C, recomputed (uncached) reference; (d) weight 0 -> zero cotangent; (e) the SFT
token scale is the spec's fp32(1/n). CPU-only, seconds."""
import importlib.util
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx import block
from exl3_mlx import stqtrain as T

TREE = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("r0_train", TREE / "tools" / "r0_train.py")
R0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R0)

RANK, SITES, LAYERS = 2, ("wq_a", "wo_a", "wo_b", "w1"), (36, 37)
DIMS = {"wq_a": (8, 4), "wq_b": (4, 8), "wkv": (8, 4), "wo_b": (16, 8), "w1": (8, 6), "w3": (8, 6), "w2": (6, 8)}


class _Lin:
    def __init__(self, din, dout):
        self.m = np.zeros((din, dout))


class _W:
    def __init__(self):
        for k, (i, o) in DIMS.items():
            setattr(self, k, _Lin(i, o))
        self.wo_a = [_Lin(4, 2) for _ in range(8)]


def lin(keys):
    """The fake is LoRA-like: log-probs move only through the B tensors (zero at init), so B = 0 means 'base model'."""
    return [k for k in keys if k.endswith("lora_b")]


class FakeModel:
    calls_ref = 0

    def __init__(self, pack, layers=LAYERS):
        self.layers = tuple(layers)
        self.weights = {L: _W() for L in self.layers}

    @staticmethod
    def feats(row, keys, shapes):
        g = np.random.default_rng(int(row["i"]) + 7)
        n = len(row["input_ids"]) - row["loss_start"]
        base = (-1.5 + 0.3 * g.standard_normal(n)).astype(np.float32)
        F = {k: (0.05 * g.standard_normal((n,) + shapes[k])).astype(np.float32) for k in keys}
        return base, F

    def _logp(self, row, lora, scale):
        P = T.lora_to_tensors(lora)
        keys = sorted(P)
        base, F = self.feats(row, keys, {k: P[k].shape for k in keys})
        lin_ = sum(np.tensordot(F[k], P[k], axes=P[k].ndim) for k in lin(keys))
        return (base + np.float32(scale) * lin_.astype(np.float32)).astype(np.float32), F

    def logprob(self, row, lora, scale):
        if scale == 0.0:
            FakeModel.calls_ref += 1
        return self._logp(row, lora, scale)[0]

    def rows_grads(self, rows, lora, scale, fns):
        return [self.row_grads(r, lora, scale, f) for r, f in zip(rows, fns)]

    def row_grads(self, row, lora, scale, token_scale_fn):
        logp, F = self._logp(row, lora, scale)
        cot = np.asarray(token_scale_fn(-logp), np.float32)  # cotangent of NLL_t = -logp_t
        lk = lin(sorted(F))
        g = {k: (-np.float32(scale) * np.tensordot(cot, F[k], axes=1)).astype(np.float32) if k in lk
             else np.zeros(F[k].shape[1:], np.float32) for k in F}
        grads = T.tensors_to_lora(g, self.layers, SITES)
        return grads, {"logp": logp, "nll_sum": float(-logp.sum()), "cot": cot, "route_flips_recompute": 0}


def write_entry(d, ids, producer="dsv41-cpu", binding="b" * 64, corrupt=False):
    """A receipt-complete fake entry (exl3-frozen-prefix-disk-v1): a small state file and its sha256."""
    d.mkdir()
    st = d / "state.safetensors"
    st.write_bytes(bytes(ids[:16]) if all(0 <= x < 256 for x in ids[:16]) else b"state")
    sha = T.file_sha256(st)
    if corrupt:
        st.write_bytes(b"tampered")
    n = len(ids) - 1
    (d / "entry.json").write_text(json.dumps({
        "format": "exl3-frozen-prefix-disk-v1", "boundary": 36, "producer": producer, "binding_sha256": binding,
        "sha256": sha, "file_bytes": st.stat().st_size, "tensors": {"h": {"shape": [1, n, 4, 5120]}},
        "key": {"tokens_hex": T.tokens_hex(ids[:-1]), "shape": [1, n]}}))


def _write_data(tmp, n_pairs=4, seed=0):
    g = np.random.default_rng(seed)
    rows, meta, ents = [], [], tmp / "entries"
    ents.mkdir()
    for i in range(2 * n_pairs):
        ids = g.integers(0, 1000, 40 + i).tolist()
        rows.append({"input_ids": ids, "loss_start": 20})
        w = float(g.uniform(0.5, 1.5)) * (1 if i % 2 == 0 else -1)
        meta.append({"weight": w, "role": "pos" if i % 2 == 0 else "neg", "task": f"t{i // 2}"})
        write_entry(ents / f"e{i}", ids)
    for name in ("train", "val"):
        p = tmp / f"{name}.pairs.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        Path(str(p) + ".meta.json").write_text(json.dumps(meta))
    (tmp / "bi.json").write_text(json.dumps({"base_identity": {"config.json": "x"}}))
    return rows, meta


def _run(tmp, monkeypatch, steps=3, pairs_per_step=2, patch=None):
    monkeypatch.setattr(T, "Model", FakeModel)
    monkeypatch.setattr(R0, "require_tier_a", lambda: {"fake": True})
    monkeypatch.setattr(R0.benchlib, "environment", lambda tree: {})
    FakeModel.calls_ref = 0
    if patch:
        patch(monkeypatch)
    out = tmp / "run"
    argv = ["r0_train.py", "--pack", "x", "--entries", str(tmp / "entries"), "--data", str(tmp / "train.pairs.jsonl"),
            "--val", str(tmp / "val.pairs.jsonl"), "--base-identity", str(tmp / "bi.json"), "--out", str(out),
            "--sites", ",".join(SITES), "--rank", str(RANK), "--alpha", str(2 * RANK), "--pairs-per-step",
            str(pairs_per_step), "--max-steps", str(steps), "--max-epochs", "3", "--eval-every", "100", "--lr", "1e-1",
            "--producer", "dsv41-cpu"]
    monkeypatch.setattr(R0.sys, "argv", argv)
    R0.main()
    final = out / "ckpt" / f"step-{steps:06d}" / "adapter" / "adapter.safetensors"
    return T.load_tensors(final), out


def _reference(rows, meta, steps, pairs_per_step, lr=1e-1, scale=2.0):
    """Independent numpy trajectory of the round-0 GAW step (PLAN_ROUND0 section 2 amendment)."""
    fm = FakeModel("x")
    lora = T.init_lora(fm.weights, LAYERS, SITES, RANK, 1031)
    P = T.lora_to_tensors(lora)
    keys = sorted(P)
    rr = [{"i": i, "input_ids": r["input_ids"], "loss_start": r["loss_start"], "weight": m["weight"]}
          for i, (r, m) in enumerate(zip(rows, meta))]
    refs = [FakeModel.feats(r, keys, {k: P[k].shape for k in keys})[0] for r in rr]  # base == logpi at scale 0
    m_, v_, t = {k: np.zeros_like(P[k]) for k in keys}, {k: np.zeros_like(P[k]) for k in keys}, 0
    pairs = [(rr[i], rr[i + 1]) for i in range(0, len(rr), 2)]
    order = []
    while len(order) < steps:
        order += [pairs[s:s + pairs_per_step] for s in range(0, len(pairs), pairs_per_step)]
    for chunk in order[:steps]:
        acc = None
        for r in [x for p in chunk for x in p]:
            base, F = FakeModel.feats(r, keys, {k: P[k].shape for k in keys})
            logp = base + np.float32(scale) * sum(np.tensordot(F[k], P[k], axes=P[k].ndim) for k in lin(keys)).astype(np.float32)
            delta = logp.astype(np.float64) - refs[r["i"]].astype(np.float64)
            mask = (delta < math.log(2)) if r["weight"] > 0 else (delta > math.log(0.8))
            cot = np.float32(r["weight"]) * mask.astype(np.float32) / np.float32(2048.0)
            g = {k: (-np.float32(scale) * np.tensordot(cot.astype(np.float32), F[k], axes=1)).astype(np.float32)
                 if k in lin(keys) else np.zeros_like(P[k]) for k in keys}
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


def _close(a, b):
    return all(np.allclose(a[k], b[k], rtol=1e-5, atol=1e-7) for k in b)


def test_a_trainer_matches_numpy_reference(tmp_path, monkeypatch):
    rows, meta = _write_data(tmp_path)
    got, out = _run(tmp_path, monkeypatch)
    ref = _reference(rows, meta, 3, 2)
    moved = max(float(np.abs(ref[k] - T.lora_to_tensors(T.init_lora(FakeModel("x").weights, LAYERS, SITES, RANK, 1031))[k]).max()) for k in ref)
    assert moved > 1e-4, "reference did not move: the test would be vacuous"
    assert _close(got, ref)
    assert FakeModel.calls_ref == len(rows) + 0, "reference must be computed once per row (cached), never per visit"
    cfg = json.loads((out / "export" / "adapter_config.json").read_text())
    assert cfg["format"].endswith("-wide1") and cfg["targets"] == sorted(["wq_a", "wo_a", "wo_b", "shexp_w1"])
    assert cfg["wo_a_groups"] == 8 and cfg["rank"] == RANK


DEFECTS = {
    "neg_sign_flipped": lambda mp: mp.setattr(T, "gaw_token_scale", lambda w, ref: (lambda f: (lambda nll: f(nll) * (np.float32(-1) if w < 0 else np.float32(1))))(_orig_scale(w, ref))),
    "masks_never_applied": lambda mp: mp.setattr(T, "gaw_token_scale", lambda w, ref: (lambda nll: np.full(nll.shape, np.float32(w) / np.float32(2048.0), np.float32))),
    "row_length_normalised": lambda mp: mp.setattr(T, "gaw_token_scale", lambda w, ref: (lambda f: (lambda nll: f(nll) * np.float32(2048.0 / nll.size)))(_orig_scale(w, ref))),
}
_orig_scale = T.gaw_token_scale


@pytest.mark.parametrize("defect", sorted(DEFECTS))
def test_c_planted_defects_go_red(tmp_path, monkeypatch, defect):
    rows, meta = _write_data(tmp_path)
    got, _ = _run(tmp_path, monkeypatch, patch=DEFECTS[defect])
    assert not _close(got, _reference(rows, meta, 3, 2)), f"defect {defect} not detected"


def test_c_uncached_reference_goes_red(tmp_path, monkeypatch):
    rows, meta = _write_data(tmp_path)

    def recompute_every_visit(mp):
        orig_cache = R0.reference_cache
        def per_visit(model, rows_, lora, out, *rest):
            refs = orig_cache(model, rows_, lora, out, *rest)
            class Recomputing(dict):
                def __getitem__(self, k):
                    r = next(x for x in rows_ if R0.row_id(x) == k)
                    return model.logprob(r, lora, 0.0)
            return Recomputing(refs)
        mp.setattr(R0, "reference_cache", per_visit)
    _run(tmp_path, monkeypatch, patch=recompute_every_visit)
    assert FakeModel.calls_ref > len(rows), "the cache counter must see the per-visit recomputation"


def test_d_zero_weight_zero_cotangent():
    fn = T.gaw_token_scale(0.0, np.zeros(5, np.float32))
    assert not np.any(fn(np.ones(5, np.float32)))


def test_e_sft_scale_is_spec():
    fn = T.sft_token_scale(7)
    assert np.all(fn(np.zeros(7, np.float32)) == np.float32(1.0 / 7))


def test_gaw_masks():
    ref = np.array([-1.0, -1.0, -1.0, -1.0], np.float32)
    nll = -np.array([-1.0, -1.0 + math.log(2) + 1e-3, -1.0 + math.log(0.8) - 1e-3, -1.0 + math.log(0.8) + 1e-3], np.float32)
    pos = T.gaw_token_scale(0.5, ref)(nll)
    neg = T.gaw_token_scale(-0.5, ref)(nll)
    assert list(pos != 0) == [True, False, True, True]  # positives drop once Delta >= log 2
    assert list(neg != 0) == [True, True, False, True]  # negatives drop once Delta <= log 0.8
    assert pos[0] == np.float32(0.5 / 2048) and neg[0] == np.float32(-0.5 / 2048)
