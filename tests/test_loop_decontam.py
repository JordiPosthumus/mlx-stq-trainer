"""tools/loop_decontam.py: benchmark statements / reference code / repos in a training row are caught and dropped, and
the receipt binds the exact clean rows bytes (the trainer refuses rows without one)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import loop_decontam as D  # noqa: E402

STATEMENT = ("Given an array of n integers and q queries, each query asks for the number of distinct values in the "
             "subarray from l to r inclusive. Print one line per query with the answer modulo 998244353 and stop "
             "reading input when a zero query appears.")
TOK = Path("/Volumes/Mover/model-work/loop/tokenizer-r1-snapshot/tokenizer.json")


def _index():
    return D.Index([{"bench": "livecodebench", "id": "q1", "repo": None, "text": STATEMENT},
                    {"bench": "swebench_verified", "id": "django__django-1", "repo": "django/django",
                     "text": "Fix the queryset ordering bug when annotate is combined with values."},
                    {"bench": "mbpp", "id": "7", "repo": None, "text": "def f(x): return x"}])


def test_ngram_repo_and_link_hits():
    idx = _index()
    assert idx.hits("Write a parser for INI files.", None, 0.2) == []
    h = idx.hits("Solve this: " + STATEMENT + " Use fast IO.", None, 0.2)
    assert [x["rule"] for x in h] == ["ngram"] and h[0]["id"] == "q1" and h[0]["containment"] == 1.0
    half = " ".join(STATEMENT.split()[:20])  # a partial copy still trips the containment threshold
    assert any(x["id"] == "q1" for x in idx.hits(half, None, 0.2))
    assert idx.hits("unrelated", "django/django", 0.2)[0]["rule"] == "repo"
    assert idx.hits("unrelated", "https://github.com/Django/django.git", 0.2)[0]["rule"] == "repo"
    assert idx.hits("see https://github.com/django/django/pull/1", None, 0.2)[0]["rule"] == "repo_link"
    assert idx.hits("unrelated", "someone/other-repo", 0.2) == []
    assert any(x["id"] == "7" for x in idx.hits("def f(x): return x", None, 0.2))  # a short item is one shingle


def test_receipt_binds_the_clean_bytes(tmp_path):
    rows = tmp_path / "rows.clean.jsonl"
    rows.write_text('{"a": 1}\n')
    assert "no decontamination receipt" in D.check_receipt(rows)
    rows.with_suffix(".decontam.json").write_text(json.dumps({"rows_sha256": D.sha256_file(rows), "pass": True}))
    assert D.check_receipt(rows) is None
    rows.write_text('{"a": 2}\n')
    assert "other bytes" in D.check_receipt(rows)


@pytest.mark.skipif(not TOK.exists(), reason="DeepSeek tokenizer snapshot not on this host")
def test_end_to_end_drops_contaminated_rows(tmp_path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOK))
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
    rows = [{"id": "r0", "key": "k0", "source": "jackrong", "input_ids": enc("Sort the list and print it.")},
            {"id": "r1", "key": "k1", "source": "jackrong", "input_ids": enc("Problem: " + STATEMENT)},
            {"id": "r2", "key": "k2", "source": "agent", "repo": "django/django", "input_ids": enc("ls -la")}]
    src = tmp_path / "rows.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "keys.txt").write_text("k0\nk1\nk2\n")
    bench = tmp_path / "bench.jsonl"
    bench.write_text("".join(json.dumps(it) + "\n" for it in _index().items))
    out = tmp_path / "rows.clean.jsonl"
    D.main(["--tokenizer", str(TOK), "--rows", str(src), "--keys", str(tmp_path / "keys.txt"),
            "--bench-jsonl", str(bench), "--out-rows", str(out), "--out-keys", str(tmp_path / "keys.clean.txt")])
    assert [json.loads(x)["id"] for x in out.read_text().splitlines()] == ["r0"]
    assert (tmp_path / "keys.clean.txt").read_text().split() == ["k0"]
    assert D.check_receipt(out) is None
    rec = json.loads(out.with_suffix(".decontam.json").read_text())
    assert rec["n_dropped"] == 2 and {d["id"] for d in rec["dropped"]} == {"r1", "r2"}
    with pytest.raises(SystemExit, match="never overwrite"):
        D.main(["--tokenizer", str(TOK), "--rows", str(src), "--bench-jsonl", str(bench), "--out-rows", str(out)])
