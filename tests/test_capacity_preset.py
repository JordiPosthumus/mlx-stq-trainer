"""--capacity (PLAN_C1 6 #6): the fail-closed c1 screen preset. capacity_preset(args) fills every pre-registered value,
refuses any other value / site / missing file / wrong sha, and refuses to run while S-off or the init sha is not yet
pre-registered (CAPACITY_SHA None). CPU, no model."""
import argparse
import json

import pytest

import test_r0_gaw as G
from exl3_mlx import stqtrain as T

R0 = G.R0


def _ns(tmp, **over):
    files = {}
    for k in ("select", "init", "guard", "groups", "heldout", "armc"):
        p = tmp / f"{k}.txt"
        p.write_text(f"content of {k}\n")
        files[k] = p
    d = dict(summary="s.json", val_binding="b" * 64, val_guard_tasks=str(files["guard"]), init=str(files["init"]),
             expert_select=str(files["select"]), offline_groups=str(files["groups"]), offline_heldout=str(files["heldout"]),
             offline_armc=None, neg_row_hinge=None, pos_anchor=None, neg_code_span=False, neg_mask_spans=False,
             delivery_span=None, producer="dsv41-cpu", smoke_cache=None, sites="xexp",
             **{k: None for k in R0.CAPACITY_PREREG})
    d.update(over)
    rec = {"seed": 1031, "rank": 16, "sites": ["xexp"], "drawn_by": "stqtrain.init_lora",
           "experts_select_sha256": T.file_sha256(files["select"])}
    (tmp / "init.txt.json").write_text(json.dumps(rec))
    shas = {"select": T.file_sha256(files["select"]), "init": T.file_sha256(files["init"]),
            "val_guard": T.file_sha256(files["guard"]), "offline_groups": T.file_sha256(files["groups"]),
            "offline_heldout": T.file_sha256(files["heldout"]), "armc": T.file_sha256(files["armc"]),
            "perm": R0.CAPACITY_SHA["perm"]}
    return argparse.Namespace(**d), shas, files


def test_valid_capacity_fills_prereg(tmp_path, monkeypatch):
    a, shas, _ = _ns(tmp_path)
    monkeypatch.setattr(R0, "CAPACITY_SHA", shas)
    R0.capacity_preset(a)
    for k, v in R0.CAPACITY_PREREG.items():
        assert getattr(a, k) == v
    assert a.rank == 16 and a.alpha == 32.0 and a.objective == "ipo_code" and a.rows_per_pass == 2


def test_armc_arm_accepted_with_its_sha(tmp_path, monkeypatch):
    a, shas, files = _ns(tmp_path)
    a.offline_armc = str(files["armc"])
    monkeypatch.setattr(R0, "CAPACITY_SHA", shas)
    R0.capacity_preset(a)


MUT = {"tau": ("ipo_tau", 0.1), "lambda": ("ipo_anchor_lambda", 2.0), "lr": ("lr", 2e-4), "gps": ("groups_per_step", 8),
       "epochs": ("max_epochs", 1), "judged": ("judged_epoch", 1), "rpp": ("rows_per_pass", 1),
       "cache": ("mlx_cache_limit_gb", 4), "data_seed": ("data_seed", 1032), "seed": ("seed", 1032), "rank": ("rank", 64),
       "alpha": ("alpha", 128.0), "objective": ("objective", "gaw"), "sites": ("sites", "xexp,wq_a"),
       "attn_sites": ("sites", "wq_a,wo_b"), "producer": ("producer", "mlx-gpu"), "hinge": ("neg_row_hinge", 0.025),
       "code_flag": ("neg_code_span", True), "delivery": ("delivery_span", "code"), "smoke": ("smoke_cache", "x")}


@pytest.mark.parametrize("mut", sorted(MUT))
def test_capacity_refuses_changed_values(tmp_path, monkeypatch, mut):
    a, shas, _ = _ns(tmp_path)
    k, v = MUT[mut]
    setattr(a, k, v)
    monkeypatch.setattr(R0, "CAPACITY_SHA", shas)
    with pytest.raises(SystemExit):
        R0.capacity_preset(a)


@pytest.mark.parametrize("drop", ["summary", "val_binding", "val_guard_tasks", "init", "expert_select", "offline_groups",
                                  "offline_heldout"])
def test_capacity_refuses_missing_inputs(tmp_path, monkeypatch, drop):
    a, shas, _ = _ns(tmp_path, **{drop: None})
    monkeypatch.setattr(R0, "CAPACITY_SHA", shas)
    with pytest.raises(SystemExit):
        R0.capacity_preset(a)


@pytest.mark.parametrize("which", ["select", "init", "guard", "groups", "heldout", "armc"])
def test_capacity_refuses_a_changed_file(tmp_path, monkeypatch, which):
    a, shas, files = _ns(tmp_path)
    if which == "armc":
        a.offline_armc = str(files["armc"])
    files[which].write_text("tampered\n")
    monkeypatch.setattr(R0, "CAPACITY_SHA", shas)
    with pytest.raises(SystemExit):
        R0.capacity_preset(a)


@pytest.mark.parametrize("unset", ["select", "init"])
def test_capacity_refuses_until_select_and_init_are_preregistered(tmp_path, monkeypatch, unset):
    a, shas, _ = _ns(tmp_path)
    shas = dict(shas, **{unset: None})
    monkeypatch.setattr(R0, "CAPACITY_SHA", shas)
    with pytest.raises(SystemExit, match="not pre-registered"):
        R0.capacity_preset(a)


def test_shipped_pin_pins_s_off_and_init():
    """The committed pin holds the S-off sha (the trainer-consumed file, 88 ids == cf4c9ab5's) and the init drawn by
    tools/make_xexp_init.py (stqtrain.init_lora, PCG64(1031), r16, B = 0) for that selection."""
    assert R0.CAPACITY_SHA["select"] == "310866d494738b6258adceb4a52401dee5a4f449f576aff354406e308a45a373"
    assert R0.CAPACITY_SHA["init"] == "98b3bb4d3a707a6bd3b1c3d304395fa34aa3b425bbb939fe3772c7eae64d3f8b"


@pytest.mark.parametrize("refused", sorted(R0.CAPACITY_REFUSED_SELECT))
def test_capacity_refuses_the_all134_selections(tmp_path, monkeypatch, refused):
    a, shas, files = _ns(tmp_path)
    monkeypatch.setattr(R0, "CAPACITY_SHA", shas)
    monkeypatch.setattr(R0.T, "file_sha256", lambda p, _f=R0.T.file_sha256: refused if str(p) == a.expert_select else _f(p))
    with pytest.raises(SystemExit, match="suite-only"):
        R0.capacity_preset(a)


@pytest.mark.parametrize("field,val", [("seed", 1032), ("rank", 64), ("sites", ["wq_a"]), ("drawn_by", "x"),
                                       ("experts_select_sha256", "0" * 64)])
def test_capacity_refuses_a_wrong_init_record(tmp_path, monkeypatch, field, val):
    a, shas, _ = _ns(tmp_path)
    p = tmp_path / "init.txt.json"
    rec = json.loads(p.read_text())
    rec[field] = val
    p.write_text(json.dumps(rec))
    monkeypatch.setattr(R0, "CAPACITY_SHA", shas)
    with pytest.raises(SystemExit, match="init record"):
        R0.capacity_preset(a)


def test_capacity_refuses_init_without_record(tmp_path, monkeypatch):
    a, shas, _ = _ns(tmp_path)
    (tmp_path / "init.txt.json").unlink()
    monkeypatch.setattr(R0, "CAPACITY_SHA", shas)
    with pytest.raises(SystemExit, match="no .json record"):
        R0.capacity_preset(a)


def test_capacity_refuses_changed_optimizer_defaults(tmp_path, monkeypatch):
    a, shas, _ = _ns(tmp_path)
    monkeypatch.setattr(R0, "CAPACITY_SHA", shas)
    monkeypatch.setattr(R0, "CAPACITY_OPT", dict(R0.CAPACITY_OPT, clip=0.5))
    with pytest.raises(SystemExit, match="optimizer"):
        R0.capacity_preset(a)
