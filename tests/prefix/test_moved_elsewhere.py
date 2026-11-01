"""Move semantics: the producer's done-set includes moved-away entries, and mini_move records a move before any
delete (2026-10-31 mini incident: moved entries were recomputed)."""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / "prefix" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_producer_skips_local_and_moved_entries(tmp_path):
    prod = _load("cpu_spec_produce")
    rows = {"row_a": "A", "row_b": "B", "row_c": "C"}
    name = {"A": "n" * 63 + "a", "B": "n" * 63 + "b", "C": "n" * 63 + "c"}.get
    (tmp_path / name("A")).mkdir()
    (tmp_path / name("A") / "entry.json").write_text("{}")   # produced here, still local
    assert prod.pending_keys(list(rows), rows, tmp_path, name) == ["row_b", "row_c"]
    (tmp_path / ".moved_elsewhere").write_text(name("B") + "\n")  # produced here, then moved away
    assert prod.pending_keys(list(rows), rows, tmp_path, name) == ["row_c"]


def test_mini_move_records_moves_before_deleting(tmp_path, monkeypatch):
    mm = _load("mini_move")
    a, b = "a" * 64, "b" * 64
    sa, sb = "1" * 64, "2" * 64
    copies = tmp_path / "copies"
    copies.mkdir()
    (copies / "MANIFEST.sha256").write_text(f"{sa}  {a}/state.safetensors\n{sb}  {b}/state.safetensors\n")
    monkeypatch.setattr(mm, "STUDIO_COPIES", copies)
    monkeypatch.setattr(mm, "LOG", tmp_path / "LOG.md")
    calls = []

    def fake_sh(host, cmd, **kw):
        calls.append((host, cmd))
        if "entry.json" in cmd and "printf '%s %s %s" in cmd:
            return f"{a} {sa} 100\n{b} {sb} 200\n"
        if cmd.startswith("cat ") and "MANIFEST" in cmd:
            return f"{sa}  {a}/state.safetensors\n{sb}  {b}/state.safetensors\n"
        if cmd.startswith("lsof"):
            return ""
        if ".moved_elsewhere" in cmd:
            return ""
        if "rm \"$d/entry.json\"" in cmd:
            return "deleted 2\n/dev/disk 1 1 1\n"
        raise AssertionError(f"unexpected command {cmd[:80]}")

    monkeypatch.setattr(mm, "sh", fake_sh)
    monkeypatch.setattr(sys, "argv", ["mini_move.py"])
    mm.main()
    rec = [i for i, (_, c) in enumerate(calls) if ".moved_elsewhere" in c]
    dele = [i for i, (_, c) in enumerate(calls) if "rm \"$d/entry.json\"" in c]
    assert rec and dele and rec[0] < dele[0], "moves must be recorded before any delete"
    assert a in calls[rec[0]][1] and b in calls[rec[0]][1]
    assert "mini move batch" in (tmp_path / "LOG.md").read_text()


def test_mini_move_aborts_on_sha_mismatch(tmp_path, monkeypatch):
    mm = _load("mini_move")
    a, sa = "a" * 64, "1" * 64
    copies = tmp_path / "copies"
    copies.mkdir()
    (copies / "MANIFEST.sha256").write_text(f"{sa}  {a}/state.safetensors\n")
    monkeypatch.setattr(mm, "STUDIO_COPIES", copies)
    monkeypatch.setattr(mm, "LOG", tmp_path / "LOG.md")
    deletes = []

    def fake_sh(host, cmd, **kw):
        if "printf '%s %s %s" in cmd:
            return f"{a} {sa} 100\n"
        if cmd.startswith("cat ") and "MANIFEST" in cmd:
            return f"{'9' * 64}  {a}/state.safetensors\n"   # target sha differs from production
        if "rm " in cmd or ".moved_elsewhere" in cmd:
            deletes.append(cmd)
        return ""

    monkeypatch.setattr(mm, "sh", fake_sh)
    monkeypatch.setattr(sys, "argv", ["mini_move.py"])
    try:
        mm.main()
        raise AssertionError("expected an abort")
    except SystemExit as e:
        assert "ABORT" in str(e)
    assert not deletes
