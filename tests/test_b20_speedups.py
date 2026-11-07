"""CPU tests of the B20 full-run speedups (kforge PLAN_B20 section 13; tools/b20_r0_train.py --trim-tail / --stream /
--offpath-reads, tools/b20_offpath_read.py, tools/b20_compare_reads.py), on the fake-model end-to-end harness of
test_b20_sft_diff.py. No pack, no GPU. The real-weight trim check is tools/b20_trim_check.py (GPU, not run here)."""
import json
import shutil
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_b20_sft_diff as S  # noqa: E402

B, T = S.B, S.T
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import b20_compare_reads as CMP  # noqa: E402
import b20_offpath_read as OPR  # noqa: E402


# ------------------------------------------------------------------------------------------------ causal fake
class CausalFake(S.FakeB20):
    """FakeB20 whose per-token base / u at supervised offset t depend only on input_ids[:loss_start + t + 1] (a causal
    model): a trimmed row's log-probs are exactly the untrimmed prefix's. Records every training row (i, ids length,
    entry) and every read row (i, ids length)."""
    trained, read = [], []
    offset = 0.0  # > 0: log-probs move with scale even at B = 0 (to trip the step-0 exact-zero check)

    def _feats(self, row, P):
        ids, ls = row["input_ids"], row["loss_start"]
        n = len(ids) - ls
        base, u = np.empty(n, np.float32), np.empty(n, np.float32)
        for t in range(n):
            g = np.random.default_rng(zlib.crc32(np.asarray(ids[:ls + t + 1], "<i8").tobytes()))
            base[t], u[t] = -1.5 + 0.3 * g.standard_normal(), g.standard_normal()
        for k in P:
            if k not in self._v:
                self._v[k] = (0.05 * np.random.default_rng(zlib.crc32(k.encode())).standard_normal(P[k].shape)).astype(np.float32)
        return base, u

    def logprob(self, row, lora, scale):
        if not getattr(self, "_in_grads", False):
            CausalFake.read.append((row["i"], len(row["input_ids"])))
        return (super().logprob(row, lora, scale) + np.float32(CausalFake.offset * scale)).astype(np.float32)

    def row_grads(self, row, lora, scale, fn):
        assert row["entry"] is not None and Path(row["entry"]).is_dir(), row["entry"]
        CausalFake.trained.append((row["i"], len(row["input_ids"]), str(row["entry"])))
        self._in_grads = True
        try:
            return super().row_grads(row, lora, scale, fn)
        finally:
            self._in_grads = False


def _patch(mp):
    S._patch(mp)
    CausalFake.trained.clear()
    CausalFake.read.clear()
    CausalFake.offset = 0.0
    mp.setattr(B.T, "Model", CausalFake)


def _rows(tmp):
    return [json.loads(x) for x in (tmp / "b20.rows.jsonl").read_text().splitlines()]


def _entry_of(tmp, ids):
    return T.index_entries(tmp / "entries")[T.tokens_hex(ids[:-1])]


def _e1(tmp, perm, uncached):
    """PLAN_B20 s14.9: epoch-1 group order = stream_order over the permutation with the positives' strata."""
    meta = json.loads((tmp / "b20.rows.jsonl.meta.json").read_text())
    meta = meta["rows"] if isinstance(meta, dict) else meta
    strata = {m["group"]: m["stratum"] for m in meta if m["role"] == "pos"}
    order = B.stream_order([g not in uncached for g in perm], [strata[g] for g in perm])
    return [perm[j] for j in order]


def _steps(out):
    return [e for e in S._log(out) if e["event"] == "step"]


def _sleeper(mp, hook):
    calls = []

    def fake_sleep(s):
        calls.append(s)
        hook(len(calls))
    mp.setattr(B.time, "sleep", fake_sleep)
    return calls


# ------------------------------------------------------------------------------------------------ 1. --trim-tail
def test_trim_row_cuts_after_the_last_supervised_token():
    ids = list(range(100, 130))
    r = {"i": 0, "input_ids": ids, "loss_start": 6, "entry": "/e"}
    m = np.zeros(24, bool)
    m[[3, 4, 10, 15]] = True
    r["mask"] = m
    t, info = B.trim_row(r)
    assert t["input_ids"] == ids[:6 + 15 + 1] and t["loss_start"] == 6 and t["entry"] == "/e"
    assert t["mask"].shape == (16,) and t["mask"].sum() == 4 and np.array_equal(t["mask"], m[:16])
    assert info == {"tokens": 16, "tokens_untrimmed": 24, "tail_removed": 8, "ids": 21, "ids_untrimmed": 29}
    assert r["input_ids"] == ids and r["mask"].shape == (24,)  # the original row is untouched
    w, wt = B.sft_diff_scale(m)(None), B.sft_diff_scale(t["mask"])(None)
    assert np.array_equal(wt, w[:16]) and not w[16:].any()  # same 1/|M| normalisation, the tail had zero weight
    m2 = np.zeros(24, bool)
    m2[23] = True
    t2, info2 = B.trim_row(dict(r, mask=m2))
    assert t2["input_ids"] == ids and info2["tail_removed"] == 0
    with pytest.raises(ValueError):
        B.trim_row(dict(r, mask=np.zeros(24, bool)))


def test_causal_fake_is_causal():
    m = CausalFake("p", range(21, 40), 20, (20,))
    row = {"i": 0, "input_ids": list(range(50, 80)), "loss_start": 5, "role": "pos"}
    lora = T.init_lora(m.weights, m.layers, S.SITES8, 64, 1)
    lora = {L: {s: (a, b + 0.01) for s, (a, b) in d.items()} for L, d in lora.items()}
    full = m.logprob(row, lora, 2.0)
    cut = m.logprob(dict(row, input_ids=row["input_ids"][:20]), lora, 2.0)
    assert np.array_equal(full[:15], cut)


def test_trim_tail_same_training_and_untrimmed_reads(tmp_path, monkeypatch):
    _patch(monkeypatch)
    argv = S._setup(tmp_path)
    B.main(argv + ["--out", str(tmp_path / "plain"), "--pilot"])
    plain_trained, plain_read = list(CausalFake.trained), list(CausalFake.read)
    CausalFake.trained.clear()
    CausalFake.read.clear()
    B.main(argv + ["--out", str(tmp_path / "trim"), "--pilot", "--trim-tail"])
    p, t = _steps(tmp_path / "plain"), _steps(tmp_path / "trim")
    assert len(p) == len(t) == 16
    for a, b in zip(p, t):
        assert b["loss"] == a["loss"] and b["grad_norm"] == a["grad_norm"]  # exactly: the fake is causal
        assert b["masked_tokens"] == a["masked_tokens"] and b["rows"] == a["rows"]
        assert b["tokens_untrimmed"] == a["tokens"] and b["tokens"] < a["tokens"]
        assert b["tail_removed"] == b["tokens_untrimmed"] - b["tokens"] > 0
        assert b["ids_untrimmed"] - b["ids"] == b["tail_removed"]
        assert "tail_removed" not in a and "tokens_untrimmed" not in a  # flag off: the step record is unchanged
    ap = T.load_tensors(tmp_path / "plain" / "ckpt" / "step-000016" / "adapter" / "adapter.safetensors")
    at = T.load_tensors(tmp_path / "trim" / "ckpt" / "step-000016" / "adapter" / "adapter.safetensors")
    assert set(ap) == set(at) and all(np.array_equal(ap[k], at[k]) for k in ap)
    # training forwards trimmed rows (same rows, same entries, shorter); reads see the full rows
    assert [x[0] for x in CausalFake.trained] == [x[0] for x in plain_trained]
    assert [x[2] for x in CausalFake.trained] == [x[2] for x in plain_trained]
    assert all(b[1] < a[1] for a, b in zip(plain_trained, CausalFake.trained))
    assert sorted(CausalFake.read) == sorted(plain_read)
    full = {len(json.loads(x)["input_ids"]) for f in ("b20.rows.jsonl", "round0.rows.jsonl")
            for x in (tmp_path / f).read_text().splitlines()}
    assert full == {31, 32} and {n for _, n in CausalFake.read} == full  # every read row at its full length
    assert all(n < 32 for _, n, _ in CausalFake.trained)  # every trained positive (32 ids) was cut
    tr = json.loads((tmp_path / "trim" / "heldout-step-000016.json").read_text())
    pl = json.loads((tmp_path / "plain" / "heldout-step-000016.json").read_text())
    assert [r["len"] for r in tr["rows"]] == [r["len"] for r in pl["rows"]]
    assert tr["heldout"]["D"] == pl["heldout"]["D"] and tr["train"] == pl["train"]
    assert json.loads((tmp_path / "trim" / "run.json").read_text())["speedups"]["trim_tail"] is True
    assert "speedups" not in json.loads((tmp_path / "plain" / "run.json").read_text())


# ------------------------------------------------------------------------------------------------ 2. --stream
def test_speedup_flags_default_off_and_checked():
    a = B.parse_args(S._argv())
    assert (a.trim_tail, a.stream, a.offpath_reads, a.stream_max_wait_h, a.stream_poll_s) == (False, False, False, 6.0, 60.0)
    assert B.check_prereg(B.parse_args(S._argv() + ["--trim-tail", "--stream", "--offpath-reads"]))[3] == "FULL"
    for bad in (["--stream-max-wait-h", "0"], ["--stream-poll-s", "-1"]):
        with pytest.raises(SystemExit):
            B.check_prereg(B.parse_args(S._argv() + ["--stream"] + bad))


def test_stream_order_partition_is_stable():
    assert B.stream_order([True, False, True, False, True]) == [0, 2, 4, 1, 3]
    assert B.stream_order([True] * 4) == [0, 1, 2, 3] and B.stream_order([False] * 3) == [0, 1, 2]
    assert B.stream_order([False, True, False, True]) == [1, 3, 0, 2]


def test_index_entries_rsync_tmp_skip_and_duplicate_refusal(tmp_path):
    S._entry_dir(tmp_path / "r" / "a", list(range(10)))
    S._entry_dir(tmp_path / "r" / "b" / ".~tmp~", list(range(20, 30)))
    assert len(T.index_entries(tmp_path / "r")) == 2  # default: unchanged (the staging copy is indexed)
    assert len(T.index_entries(tmp_path / "r", skip_rsync_tmp=True)) == 1
    S._entry_dir(tmp_path / "r2" / "a", list(range(10)))
    for skip in (False, True):
        with pytest.raises(ValueError, match="two entry directories"):
            T.index_entries(tmp_path / "r", tmp_path / "r2", skip_rsync_tmp=skip)


def test_stream_withheld_entry_waits_then_trains_in_partition_order(tmp_path, monkeypatch):
    _patch(monkeypatch)
    argv = S._setup(tmp_path)
    rows = _rows(tmp_path)
    k = 1  # group 1's positive (file row 2) is not cached at launch
    d = _entry_of(tmp_path, rows[2 * k]["input_ids"])
    held = tmp_path / "held" / d.name
    held.parent.mkdir()
    shutil.move(str(d), str(held))
    stage = d.parent / ".~tmp~" / d.name

    def hook(n):
        if n == 2:  # rsync --delay-updates staging: not an entry yet
            stage.parent.mkdir()
            shutil.copytree(held, stage)
        if n == 4:
            shutil.move(str(held), str(d))
            shutil.rmtree(stage.parent)
    calls = _sleeper(monkeypatch, hook)
    out = tmp_path / "run"
    B.main(argv + ["--out", str(out), "--smoke", "--max-steps", "4", "--stream", "--offpath-reads"])
    run = json.loads((out / "run.json").read_text())
    st = run["speedups"]["stream"]
    perm = [int(x) for x in np.random.default_rng(1031).permutation(6)]
    e1 = _e1(tmp_path, perm, {k})
    assert st["cached_groups_at_launch"] == 5 and st["rows_unverified_at_launch"] == [2 * k]
    assert st["order_epoch1_groups"] == e1 and st["order_epoch1_sha256"] == B.order_sha(e1)
    assert st["order_epochs2plus_sha256"] == B.order_sha(perm) == run["perm_sha256"]
    steps = _steps(out)
    assert [s["group_ids"] for s in steps] == [e1[:4], e1[4:], perm[:4], perm[4:]]  # epoch 2 reverts to the permutation
    assert [s["epoch"] for s in steps] == [0, 0, 1, 1]
    waits = [e for e in S._log(out) if e["event"] == "wait"]
    assert len(calls) == 4 and len(waits) == 4 and all(w["missing"] == [2 * k] and w["step"] == 2 for w in waits)
    assert all(w["what"] == "train" and w["reasons"][str(2 * k)] == "absent" for w in waits)
    assert steps[1]["wait_s"] == 4 * 60.0 and steps[0]["wait_s"] == 0.0
    # never skipped, never substituted: the withheld positive trained in step 2 from its own (released) entry
    i_pos = [x for x in CausalFake.trained if x[0] == 2 * k]
    assert len(i_pos) == 2 and all(x[2] == str(d) for x in i_pos)
    assert [e["event"] for e in S._log(out)][-1] == "end"
    assert (out / "ckpt" / "step-000000" / "READ_REQUEST").exists()


def test_stream_inline_reads_wait_for_the_train_subset(tmp_path, monkeypatch):
    _patch(monkeypatch)
    argv = S._setup(tmp_path)
    rows = _rows(tmp_path)
    d = _entry_of(tmp_path, rows[7]["input_ids"])  # group 3's negative: read only (train subset), never forwarded
    held = tmp_path / "held"
    shutil.move(str(d), str(held))
    _sleeper(monkeypatch, lambda n: shutil.move(str(held), str(d)) if n == 2 else None)
    out = tmp_path / "run"
    B.main(argv + ["--out", str(out), "--smoke", "--max-steps", "1", "--stream"])
    waits = [e for e in S._log(out) if e["event"] == "wait"]
    assert len(waits) == 2 and all(w["what"] == "train_subset" and w["step"] == 0 and w["missing"] == [7] for w in waits)
    assert (out / "heldout-step-000000.json").exists() and (out / "heldout-step-000001.json").exists()


def test_stream_bad_sha_and_unlisted_binding_are_not_used(tmp_path, monkeypatch):
    _patch(monkeypatch)
    argv = S._setup(tmp_path)
    rows = _rows(tmp_path)
    perm = [int(x) for x in np.random.default_rng(1031).permutation(6)]
    g_sha, g_bind = perm[0], perm[1]
    d_sha = _entry_of(tmp_path, rows[2 * g_sha]["input_ids"])
    good = (d_sha / "state.safetensors").read_bytes()
    (d_sha / "state.safetensors").write_bytes(b"\x00" + good[1:])  # a corrupted (or partly written) state file
    d_bind = _entry_of(tmp_path, rows[2 * g_bind]["input_ids"])
    ej = json.loads((d_bind / "entry.json").read_text())
    ej["binding_sha256"] = "c" * 64  # a binding not (yet) in the allowed list
    (d_bind / "entry.json").write_text(json.dumps(ej))

    def hook(n):
        if n == 2:
            (d_sha / "state.safetensors").write_bytes(good)
        if n == 3:
            bl = json.loads((tmp_path / "bind.json").read_text())
            (tmp_path / "bind.json").write_text(json.dumps(bl + [{"producer": "dsv41-cpu", "binding_sha256": "c" * 64}]))
    calls = _sleeper(monkeypatch, hook)
    out = tmp_path / "run"
    B.main(argv + ["--out", str(out), "--smoke", "--max-steps", "2", "--stream", "--offpath-reads"])
    run = json.loads((out / "run.json").read_text())
    st = run["speedups"]["stream"]
    assert sorted(st["rows_unverified_at_launch"]) == sorted([2 * g_sha, 2 * g_bind])
    assert st["order_epoch1_groups"] == _e1(tmp_path, perm, {g_sha, g_bind})  # both behind the cached groups
    assert set(st["order_epoch1_groups"][-2:]) == {g_sha, g_bind}
    waits = [e for e in S._log(out) if e["event"] == "wait"]
    assert len(calls) == 3
    assert "sha256" in waits[0]["reasons"][str(2 * g_sha)] and "not allowed" in waits[0]["reasons"][str(2 * g_bind)]
    assert waits[-1]["missing"] == [2 * g_bind]
    trained_ids = [x[0] for x in CausalFake.trained]
    assert trained_ids.count(2 * g_sha) == 1 and trained_ids.count(2 * g_bind) == 1
    assert trained_ids.index(2 * g_sha) >= 4  # not in step 1: only after the sha verified
    end = S._log(out)[-1]
    assert end["event"] == "end" and end["entries_mix_final"]["dsv41-cpu@cccccccccccc"] == 1
    assert sum(end["entries_mix_final"].values()) == 12


def test_stream_max_wait_stops_nonzero(tmp_path, monkeypatch):
    _patch(monkeypatch)
    argv = S._setup(tmp_path)
    rows = _rows(tmp_path)
    d = _entry_of(tmp_path, rows[0]["input_ids"])
    shutil.move(str(d), str(tmp_path / "held"))
    calls = _sleeper(monkeypatch, lambda n: None)
    out = tmp_path / "run"
    with pytest.raises(SystemExit, match="cumulative wait"):
        B.main(argv + ["--out", str(out), "--smoke", "--max-steps", "2", "--stream", "--offpath-reads",
                       "--stream-max-wait-h", "0.05"])
    log = S._log(out)
    assert len(calls) == 3 and log[-1]["event"] == "stop" and log[-1]["missing"] == [0]
    assert not [x for x in CausalFake.trained if x[0] == 0]


def test_stream_duplicate_key_mid_run_is_refused(tmp_path, monkeypatch):
    _patch(monkeypatch)
    argv = S._setup(tmp_path)
    rows = _rows(tmp_path)
    d = _entry_of(tmp_path, rows[0]["input_ids"])
    held = tmp_path / "held"
    shutil.move(str(d), str(held))

    def hook(n):  # the row appears in TWO directories (two hosts' copies)
        shutil.copytree(held, d)
        shutil.copytree(held, d.parent / "other-host" / d.name)
    _sleeper(monkeypatch, hook)
    out = tmp_path / "run"
    with pytest.raises(SystemExit, match="refused"):
        B.main(argv + ["--out", str(out), "--smoke", "--max-steps", "2", "--stream", "--offpath-reads"])
    assert S._log(out)[-1]["event"] == "stop"


# ------------------------------------------------------------------------------------------------ 3. --offpath-reads
def _reader_argv(tmp, run_dir, step, out=None):
    argv = ["--run-dir", str(run_dir), "--step", str(step), "--pack", str(tmp / "pack"), "--entries", str(tmp / "entries"),
            "--heldout-data", str(tmp / "round0.rows.jsonl"), "--heldout-groups", str(tmp / "ho-groups.txt"),
            "--s-ho", str(tmp / "S_ho.json"), "--data", str(tmp / "b20.rows.jsonl")]
    return argv + (["--out", str(out)] if out is not None else [])


EXTRA = {"reader_host", "reader_chip", "offpath", "offpath_meta"}


def _same_schema(a, b, path=""):
    """b has a's keys (recursively, through dicts and the first element of lists), b may add EXTRA at the top."""
    if isinstance(a, dict):
        assert set(b) - (EXTRA if path == "" else set()) == set(a), (path, set(a) ^ set(b))
        for k in a:
            _same_schema(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list) and a and isinstance(a[0], dict):
        assert len(a) == len(b)
        _same_schema(a[0], b[0], path + "[0]")


def test_offpath_trainer_writes_read_requests_and_no_reads(tmp_path, monkeypatch):
    _patch(monkeypatch)
    out = tmp_path / "run"
    B.main(S._setup(tmp_path) + ["--out", str(out), "--pilot", "--offpath-reads"])
    assert not list(out.glob("heldout-step-*.json")) and not (out / "ref").exists() and CausalFake.read == []
    run = json.loads((out / "run.json").read_text())
    assert run["reader"] is None and run["ref_reused"] is None and run["speedups"]["offpath_reads"] is True
    for step in (0, 16):
        ck = out / "ckpt" / f"step-{step:06d}"
        req = json.loads((ck / "READ_REQUEST").read_text())
        cfg = json.loads((ck / "adapter" / "adapter_config.json").read_text())
        assert req["step"] == step and req["adapter_sha256"] == cfg["adapter_sha256"] == T.file_sha256(ck / "adapter" / "adapter.safetensors")
        assert req["init_sha256"] == run["init_sha256"] and req["data_sha256"] == run["data_sha256"]
        assert req["train_subset_group_ids"] == run["train_subset"]["group_ids"] and req["args"]["read_batch"] == 2
        assert not (ck / "READ_REQUEST.tmp").exists()
    a0 = T.load_tensors(out / "ckpt" / "step-000000" / "adapter" / "adapter.safetensors")
    init = T.load_tensors(out / "init.safetensors")
    assert set(a0) == set(init) and all(np.array_equal(a0[k], init[k]) for k in init)
    assert all(not v.any() for k, v in a0.items() if k.endswith("lora_b"))
    st0 = json.loads((out / "ckpt" / "step-000000" / "state.json").read_text())
    assert st0["step"] == 0 and st0["init_export"] is True
    ev = [e["event"] for e in S._log(out)]
    assert "heldout_read" not in ev and ev.count("read_request") == 2


def test_offpath_reader_reproduces_the_inline_reads(tmp_path, monkeypatch, capsys):
    _patch(monkeypatch)
    argv = S._setup(tmp_path)
    inline, off = tmp_path / "inline", tmp_path / "off"
    B.main(argv + ["--out", str(inline), "--pilot"])
    B.main(argv + ["--out", str(off), "--pilot", "--offpath-reads"])
    with pytest.raises(SystemExit, match="heldout-step-000000"):  # step 16 needs this reader's step-0 read first
        OPR.main(_reader_argv(tmp_path, off, 16))
    for step in (0, 16):
        dest = OPR.main(_reader_argv(tmp_path, off, step))
        assert dest == off / f"heldout-step-{step:06d}.json"
        A = json.loads((inline / f"heldout-step-{step:06d}.json").read_text())
        Bv = json.loads(dest.read_text())
        _same_schema(A, Bv)
        assert Bv["offpath"] is True and Bv["reader_chip"] == "fakechip" and Bv["reader_host"]
        assert json.dumps({k: v for k, v in Bv.items() if k not in EXTRA}, sort_keys=True) == json.dumps(A, sort_keys=True)
        assert CMP.main([str(inline / f"heldout-step-{step:06d}.json"), str(dest)]) == 0
        assert capsys.readouterr().out.strip().splitlines()[-1] == "PASS"
    with pytest.raises(SystemExit, match="never overwritten"):
        OPR.main(_reader_argv(tmp_path, off, 16))
    # the reader's references are its own (chip-bound sidecars in <out>/offpath-<chip>/ref), reused by the next step
    side = json.loads(next((off / "offpath-fakechip" / "ref").glob("*.json")).read_text())
    assert side["chip"] == "fakechip"
    rlog = [json.loads(x) for x in (off / "offpath-fakechip" / "log.jsonl").read_text().splitlines()]
    assert rlog[-1]["event"] == "heldout_read" and rlog[-1]["offpath"] is True
    # the pilot case: an INLINE run (no READ_REQUEST) read off-path into another dir (the section-13.3 test)
    other = tmp_path / "studio"
    with pytest.raises(SystemExit, match="--train-bindings"):  # an inline run records no binding list
        OPR.main(_reader_argv(tmp_path, inline, 0, other))
    bind = ["--train-bindings", str(tmp_path / "bind.json")]
    OPR.main(_reader_argv(tmp_path, inline, 0, other) + bind)
    OPR.main(_reader_argv(tmp_path, inline, 16, other) + bind)
    assert CMP.main([str(inline / "heldout-step-000016.json"), str(other / "heldout-step-000016.json")]) == 0
    assert json.loads((other / "heldout-step-000016.json").read_text())["offpath_meta"]["request_source"] == "run.json"


def test_offpath_reader_step0_fails_closed(tmp_path, monkeypatch):
    _patch(monkeypatch)
    off = tmp_path / "off"
    B.main(S._setup(tmp_path) + ["--out", str(off), "--pilot", "--offpath-reads"])
    # (a) the exact-zero check itself: B == 0 but the read moves with scale -> c != 0 -> refused, nothing written
    CausalFake.offset = 1e-3
    with pytest.raises(SystemExit, match="step-0 reference check"):
        OPR.main(_reader_argv(tmp_path, off, 0))
    assert not (off / "heldout-step-000000.json").exists()
    CausalFake.offset = 0.0
    # (b) a non-zero "init" adapter at step 0 is refused before any read
    ck = off / "ckpt" / "step-000000"
    shutil.move(str(ck / "adapter"), str(tmp_path / "adapter-orig"))
    t = T.load_tensors(tmp_path / "adapter-orig" / "adapter.safetensors")
    k = sorted(x for x in t if x.endswith("lora_b"))[0]
    t[k] = t[k] + 0.01
    m = CausalFake("p", range(21, 40), 20, (20,))
    T.export_adapter(T.tensors_to_lora(t, m.layers, S.SITES8), ck / "adapter", rank=64, alpha=128.0,
                     base_identity={"fake": True})
    req = json.loads((ck / "READ_REQUEST").read_text())
    req["adapter_sha256"] = json.loads((ck / "adapter" / "adapter_config.json").read_text())["adapter_sha256"]
    (ck / "READ_REQUEST").write_text(json.dumps(req))
    with pytest.raises(SystemExit, match="init B != 0"):
        OPR.main(_reader_argv(tmp_path, off, 0))
    assert not (off / "heldout-step-000000.json").exists()


def test_offpath_reader_refuses_a_step0_read_from_another_chip(tmp_path, monkeypatch):
    _patch(monkeypatch)
    off = tmp_path / "off"
    B.main(S._setup(tmp_path) + ["--out", str(off), "--pilot", "--offpath-reads"])
    OPR.main(_reader_argv(tmp_path, off, 0))
    monkeypatch.setattr(B.benchlib, "environment", lambda tree: {"device": {"device_name": "otherchip"}})
    with pytest.raises(SystemExit, match="chip"):
        OPR.main(_reader_argv(tmp_path, off, 16))


# ------------------------------------------------------------------------------------------------ comparator
def _cmp(tmp, A, Bv, capsys):
    pa, pb = tmp / "A.json", tmp / "B.json"
    pa.write_text(json.dumps(A))
    pb.write_text(json.dumps(Bv))
    rc = CMP.main([str(pa), str(pb), "--out", str(tmp / "cmp.json")])
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert (rc == 0) == (last == "PASS") and json.loads((tmp / "cmp.json").read_text())["verdict"] == ("PASS" if rc == 0 else "FAIL")
    return rc, last


def _read16(tmp, monkeypatch):
    _patch(monkeypatch)
    out = tmp / "inline"
    B.main(S._setup(tmp) + ["--out", str(out), "--pilot"])
    return json.loads((out / "heldout-step-000016.json").read_text())


def test_compare_reads_pass_and_fail_cases(tmp_path, monkeypatch, capsys):
    A = _read16(tmp_path, monkeypatch)
    assert A["train"]["dose_zone"] and abs(A["heldout"]["D"]) > 0 and A["train"]["masked_nll_drop"] != 0
    cp = lambda: json.loads(json.dumps(A))  # noqa: E731
    assert _cmp(tmp_path, A, cp(), capsys)[0] == 0
    ok = cp()  # inside every tolerance
    ok["rows"][0]["c"] += 1.5e-3
    ok["ddiff_pairs"][0]["c_diff_neg"] -= 1.5e-3
    ok["heldout"]["D"] *= 1.05
    ok.update(offpath=True, reader_chip="x", reader_host="y")
    assert _cmp(tmp_path, A, ok, capsys)[0] == 0

    def bad(fn, word):
        b = cp()
        fn(b)
        rc, last = _cmp(tmp_path, A, b, capsys)
        assert rc == 1 and last.startswith("FAIL") and word in last, last
    bad(lambda b: b["rows"][3].__setitem__("c", b["rows"][3]["c"] + 3e-3), "|dc|")
    bad(lambda b: b["ddiff_pairs"][2].__setitem__("c_diff_pos", b["ddiff_pairs"][2]["c_diff_pos"] - 3e-3), "|dc_diff|")
    bad(lambda b: b["heldout"].__setitem__("D", A["heldout"]["D"] * 1.2 + np.sign(A["heldout"]["D"]) * 1e-3), "heldout_D")
    bad(lambda b: b["ddiff"].__setitem__("D_diff", -A["ddiff"]["D_diff"]), "heldout_D_diff")
    bad(lambda b: b["train"].__setitem__("masked_nll_drop", A["train"]["masked_nll_drop"] * 1.2 + np.sign(A["train"]["masked_nll_drop"]) * 1e-3), "masked_nll_drop")
    bad(lambda b: b["train"].__setitem__("dose_zone", "DOSED" if A["train"]["dose_zone"] != "DOSED" else "UNDOSED"), "dose zone")
    bad(lambda b: b["rows"].pop(), "rows differ")
    bad(lambda b: b.__setitem__("step", 56), "step")
    # a sign flip of a near-zero value inside the magnitude tolerance still fails on the sign
    z, zb = cp(), cp()
    z["train"]["train_D_diff"], zb["train"]["train_D_diff"] = 1e-4, -1e-4
    rc, last = _cmp(tmp_path, z, zb, capsys)
    assert rc == 1 and "sign" in last


# ------------------------------------------------------------------------------------------------ trim check tool (logic)
import b20_trim_check as TC  # noqa: E402


def _routes(row, layers):
    ids = row["input_ids"]
    r = np.array([[zlib.crc32(np.asarray(ids[:p + 1], "<i8").tobytes()) % 64, p % 7] for p in range(len(ids) - 1)], np.int16)
    return {L: r for L in layers}


class RoutedCausal(CausalFake):
    def row_grads(self, row, lora, scale, fn):
        g, info = super().row_grads(row, lora, scale, fn)
        return g, dict(info, route_idx=_routes(row, self.layers))


class RoutedNonCausal(S.FakeB20):  # per-token features seeded by the WHOLE row: the trim changes them
    def row_grads(self, row, lora, scale, fn):
        g, info = super().row_grads(row, lora, scale, fn)
        return g, dict(info, route_idx=_routes(row, self.layers))


def test_trim_check_tool_logic_on_fakes(tmp_path, monkeypatch, capsys):
    """CPU check of tools/b20_trim_check.py's selection / comparison / verdict (the real test is on the GPU)."""
    _patch(monkeypatch)
    S._setup(tmp_path)
    data = tmp_path / "b20.rows.jsonl"
    mp = Path(str(data) + ".meta.json")
    meta = json.loads(mp.read_text())
    for m in meta:
        if m.get("stratum"):
            m["stratum"] = {"numeric": "repair", "compile": "onpolicy"}[m["stratum"]]
    mp.write_text(json.dumps(meta))
    m = CausalFake("p", range(21, 40), 20, (20,))
    lora = T.init_lora(m.weights, m.layers, S.SITES8, 64, 1031)
    lora = {L: {s: (a, b + 0.01) for s, (a, b) in d.items()} for L, d in lora.items()}
    T.export_adapter(lora, tmp_path / "adapter", rank=64, alpha=128.0, base_identity={"fake": True})
    import hashlib
    argv = ["--pack", str(tmp_path / "pack"), "--entries", str(tmp_path / "entries"), "--data", str(data),
            "--data-sha", hashlib.sha256(data.read_bytes()).hexdigest(), "--adapter", str(tmp_path / "adapter"),
            "--train-bindings", str(tmp_path / "bind.json")]
    monkeypatch.setattr(B.T, "Model", RoutedCausal)
    assert TC.main(argv + ["--out-json", str(tmp_path / "ok.json")]) == 0
    res = json.loads((tmp_path / "ok.json").read_text())
    assert res["verdict"] == "PASS" and res["adapter_nonzero_B"] and len(res["rows"]) == 4
    assert [r["stratum"] for r in res["rows"]] == ["repair", "repair", "onpolicy", "onpolicy"]
    tails = {r["row"]: r["trim"]["tail_removed"] for r in res["rows"]}
    groups, _, _ = B.load_b20_groups(data, T.index_entries(tmp_path / "entries"), 8192, S.DD)
    for s in ("repair", "onpolicy"):  # the largest trims of each stratum were picked
        allt = sorted((B.trim_row(g[0])[1]["tail_removed"] for g in groups if g[0]["stratum"] == s), reverse=True)
        assert sorted((tails[r["row"]] for r in res["rows"] if r["stratum"] == s), reverse=True) == allt[:2]
    assert all(r["routes"]["checked"] and not r["routes"]["mismatch_layers"] and r["max_grad_rel_l2"] < 1e-6 for r in res["rows"])
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith("PASS")
    monkeypatch.setattr(B.T, "Model", RoutedNonCausal)
    assert TC.main(argv + ["--out-json", str(tmp_path / "bad.json")]) == 1
    assert json.loads((tmp_path / "bad.json").read_text())["verdict"] == "FAIL"
    with pytest.raises(SystemExit, match="never overwritten"):
        TC.main(argv + ["--out-json", str(tmp_path / "bad.json")])


def test_judged_step_is_112_and_idiom_split():
    """PLAN_B20 s14.1 / s14.2: the full run's pre-registered judged step is 112; the idiom split partitions 40 tasks."""
    import argparse
    import b20_r0_train as B
    a = argparse.Namespace(lr=3e-4, pilot=False, smoke=False, max_steps=None, smoke_groups=None, smoke_heldout=None,
                           stream_max_wait_h=6.0, stream_poll_s=60.0)
    steps, ckpts, judged, mode = B.check_prereg(a)
    assert (steps, judged, mode) == (224, 112, "FULL") and 112 in ckpts
    assert B.PREREG["judged"] == 112 and len(B.IDIOM_TASKS) == 8
    tasks = [f"t{i}" for i in range(32)] + list(B.IDIOM_TASKS)
    td = {t: (0.01 if t in B.IDIOM_TASKS else 0.0) for t in tasks}
    sp = B.idiom_split(td, td)
    assert sp["all"]["D"]["n_tasks"] == 40 and sp["non_idiom_32"]["D"]["n_tasks"] == 32 and sp["idiom_8"]["D"]["n_tasks"] == 8
    assert sp["non_idiom_32"]["D_diff"]["mean"] == 0.0 and abs(sp["idiom_8"]["D_diff"]["mean"] - 0.01) < 1e-12


def test_stream_order_interleaves_strata():
    """PLAN_B20 s14.9: the cached part is a proportional merge of the strata, each in permutation order."""
    import b20_r0_train as B
    st = ["r", "r", "r", "o", "r", "o", "r", "o"]
    cached = [True] * 6 + [False] * 2
    order = B.stream_order(cached, st)
    assert sorted(order[:6]) == [0, 1, 2, 3, 4, 5] and sorted(order[6:]) == [6, 7]
    assert [k for k in order[:6] if st[k] == "r"] == [0, 1, 2, 4] and [k for k in order[:6] if st[k] == "o"] == [3, 5]
    assert order[:6] != [0, 1, 2, 4, 3, 5]  # not a stratum-first partition
    assert B.stream_order([True, False, True, False, True]) == [0, 2, 4, 1, 3]  # no strata: unchanged


def test_stream_never_waits_on_a_negative(tmp_path, monkeypatch):
    """REVIEW2 code F6: a training step forwards only positives, so a missing NEGATIVE entry must not cause a wait."""
    _patch(monkeypatch)
    argv = S._setup(tmp_path)
    rows = _rows(tmp_path)
    d = _entry_of(tmp_path, rows[3]["input_ids"])  # group 1's negative
    held = tmp_path / "heldneg" / d.name
    held.parent.mkdir()
    shutil.move(str(d), str(held))
    calls = _sleeper(monkeypatch, lambda n: None)
    out = tmp_path / "run"
    B.main(argv + ["--out", str(out), "--smoke", "--max-steps", "2", "--stream", "--offpath-reads"])
    steps = _steps(out)
    assert len(steps) == 2 and all(s["wait_s"] == 0.0 for s in steps) and not calls
    assert not [e for e in S._log(out) if e["event"] == "wait"]
