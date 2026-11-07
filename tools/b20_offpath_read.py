#!/usr/bin/env python3
"""Off-path held-out read for a B20 run (kforge PLAN_B20 section 13.3): the trainer (--offpath-reads) saves a
checkpoint + READ_REQUEST and continues; this tool, on another host under its gpu-lock, runs the trainer's OWN read
functions (b20_r0_train.prepare / build_model / Reader / compute_references / full_read / step0_check / add_nll_drop;
nothing re-implemented) on a local copy of the run dir and writes <out>/heldout-step-NNNNNN.json with the inline read's
schema plus {"reader_host", "reader_chip", "offpath": true, "offpath_meta"}.

  MLX_METAL_GPU_ARCH=... tools/with_gpu_lock.sh b20-read -- python tools/b20_offpath_read.py \
      --run-dir <local copy of the run dir> --step N --pack <pack view> --entries <root[,root]> \
      --heldout-data <round0.rows.jsonl> --heldout-groups <groups.txt> [--s-ho <S_ho.json>] --data <b20 rows file> \
      [--ddiff-probe <kforge>/tools/round1/ddiff_probe.py] [--read-batch N] [--ref-dir <reader-local refs>] \
      [--train-bindings <json>] [--out <dir, default the run dir>]

- The request comes from <run-dir>/ckpt/step-NNNNNN/READ_REQUEST; a run with inline reads (the pilot) has none, and
  the request is rebuilt from run.json (so the section-13.3 test can read the pilot's step-16 checkpoint).
- Step 0: the adapter is ckpt/step-000000/adapter (an --offpath-reads run: the exported init, checked tensor-equal to
  init.safetensors when that is in the copy) or init.safetensors (sha == run.json init_sha256); B must be 0, then the
  trainer's step-0 exact-zero check runs and FAILS CLOSED (no output file).
- Step > 0: the masked-NLL drop needs the step-0 value from <out>/heldout-step-000000.json (refused if missing, and
  refused if that read came from another chip: the drop is an absolute-NLL difference).
- References (scale 0, B = 0) are computed on THIS host into <out>/offpath-<chip>/ref (chip-bound sidecars; reused
  all-or-nothing by later steps or from --ref-dir). Entries of the held-out and training-subset rows must exist here
  and pass sha256 + allowed-binding verification (the READ_REQUEST's binding list, or --train-bindings).
- An existing <out>/heldout-step-NNNNNN.json is never overwritten.
"""
import argparse
import json
import os
import re
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "tools"))
import b20_r0_train as B  # noqa: E402

T, R0 = B.T, B.R0


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    for f in ("--run-dir", "--pack", "--entries", "--heldout-data", "--heldout-groups", "--data"):
        ap.add_argument(f, required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--s-ho", default=None)
    ap.add_argument("--ddiff-probe", default=str(B.DDIFF_DEFAULT))
    ap.add_argument("--read-batch", type=int, default=None, help="default: the trainer's --read-batch")
    ap.add_argument("--ref-dir", default=None, help="reader-local scale-0 references (default <out>/offpath-<chip>/ref)")
    ap.add_argument("--train-bindings", default=None, help="allowed (producer, binding) list; default: READ_REQUEST's")
    ap.add_argument("--out", default=None, help="where heldout-step-NNNNNN.json goes (default: --run-dir)")
    ap.add_argument("--mlx-cache-limit-gb", type=float, default=8)
    return ap.parse_args(argv)


def load_request(run_dir, step, run):
    ck = run_dir / "ckpt" / f"step-{step:06d}"
    rq = ck / "READ_REQUEST"
    if rq.exists():
        req = json.loads(rq.read_text())
        if int(req["step"]) != step:
            raise SystemExit(f"{rq}: step {req['step']} != --step {step}")
        return dict(req, source="READ_REQUEST"), ck
    if run["args"].get("offpath_reads"):
        raise SystemExit(f"{rq}: missing (an --offpath-reads run writes one per read checkpoint)")
    if step != 0 and step not in run["ckpt_steps"]:
        raise SystemExit(f"step {step} is not a read checkpoint of {run_dir} ({run['ckpt_steps']})")
    return {"step": step, "init_sha256": run["init_sha256"], "data_sha256": run["data_sha256"],
            "heldout_data_sha256": run["heldout"]["data_sha256"], "perm_sha256": run["perm_sha256"],
            "train_subset_group_ids": run["train_subset"]["group_ids"], "train_bindings": None,
            "args": {k: run["args"].get(k) for k in B.READ_ARGS}, "source": "run.json"}, ck


def load_adapter(run_dir, ck, step, req, model, sites, comp_wkv):
    """The step's adapter through the trainer's --init loader (lora_from_file); returns (lora, scale, record)."""
    adir, init_path = ck / "adapter", run_dir / "init.safetensors"
    if adir.exists():
        cfg = json.loads((adir / "adapter_config.json").read_text())
        path = adir / "adapter.safetensors"
        sha = T.file_sha256(path)
        if sha != cfg["adapter_sha256"] or (req.get("adapter_sha256") not in (None, sha)):
            raise SystemExit(f"{path}: sha256 {sha} != adapter_config / READ_REQUEST")
        if int(cfg["rank"]) != B.PREREG["rank"] or float(cfg["alpha"]) != B.PREREG["alpha"]:
            raise SystemExit(f"{adir}: rank / alpha {cfg['rank']} / {cfg['alpha']} != the pre-registered values")
        scale = float(cfg["alpha"]) / int(cfg["rank"])
    elif step == 0:
        path, sha = init_path, T.file_sha256(init_path)
        if sha != req["init_sha256"]:
            raise SystemExit(f"{init_path}: sha256 {sha} != run init_sha256 {req['init_sha256']}")
        scale = B.PREREG["alpha"] / B.PREREG["rank"]
    else:
        raise SystemExit(f"{adir}: no adapter for step {step}")
    lora = B.lora_from_file(path, model, sites, comp_wkv, label="adapter")
    B.check_rank(lora, b_zero=(step == 0))  # step 0 = the B == 0 init (fail closed)
    if step == 0 and path != init_path and init_path.exists():
        if T.file_sha256(init_path) != req["init_sha256"]:
            raise SystemExit(f"{init_path}: sha256 != run init_sha256")
        it, at = T.load_tensors(init_path), T.load_tensors(path)
        if set(it) != set(at) or any(not (it[k] == at[k]).all() for k in it):
            raise SystemExit(f"{path}: the step-0 adapter is not the run's init draw")
    return lora, scale, {"path": str(path), "sha256": sha}


def chip_slug(chip):
    return re.sub(r"[^A-Za-z0-9]+", "-", str(chip)).strip("-") or "unknown"


def main(argv=None):
    a = parse_args(argv)
    run_dir, step = Path(a.run_dir), int(a.step)
    run = json.loads((run_dir / "run.json").read_text())
    req, ck = load_request(run_dir, step, run)
    ra = req["args"]
    out = Path(a.out) if a.out else run_dir
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"heldout-step-{step:06d}.json"
    if dest.exists():
        raise SystemExit(f"{dest} exists (never overwritten)")
    f0 = out / "heldout-step-000000.json"
    if step > 0 and not f0.exists():
        raise SystemExit(f"{f0}: missing - the step-{step} masked-NLL drop needs this reader's step-0 read")
    if (ra.get("s_ho") is None) != (a.s_ho is None):
        raise SystemExit(f"--s-ho must be given iff the run read S_ho (run: {ra.get('s_ho')})")
    dd = B.load_ddiff(a.ddiff_probe)
    B.mx.set_cache_limit(int(a.mlx_cache_limit_gb) << 30)
    tier = B.require_tier_a()
    env = B.benchlib.environment(B.TREE)
    chip, host = (env.get("device") or {}).get("device_name"), socket.gethostname()
    if not chip:
        raise SystemExit("no device name: references are chip-bound")
    nll0 = None
    if step > 0:
        rd0 = json.loads(f0.read_text())
        chip0 = rd0.get("reader_chip") if rd0.get("offpath") else ((run.get("env") or {}).get("device") or {}).get("device_name")
        if chip0 != chip:
            raise SystemExit(f"{f0}: step-0 read on chip {chip0!r}, this reader is {chip!r} (masked-NLL drop refused)")
        nll0 = rd0["train"]["masked_nll"]["mean"]
    rdir = out / f"offpath-{chip_slug(chip)}"
    rdir.mkdir(parents=True, exist_ok=True)
    log = lambda rec: R0.log(rdir, dict(rec, step_read=step))  # noqa: E731
    sites = B.model_sites()
    model = B.build_model(a.pack)
    idx = T.index_entries(*[Path(r) for r in a.entries.split(",")])
    work = rdir / f"work-step-{step:06d}"
    work.mkdir(exist_ok=True)
    rargs = SimpleNamespace(data=a.data, data_sha=req["data_sha256"], row_cap=ra["row_cap"], heldout_data=a.heldout_data,
                            heldout_summary=None, heldout_groups=a.heldout_groups, s_ho=a.s_ho, smoke=ra.get("smoke"),
                            smoke_groups=ra.get("smoke_groups"), smoke_heldout=ra.get("smoke_heldout"))
    ds = B.prepare(rargs, dd, idx, work, train_missing_ok=True)  # only the read rows need entries on this host
    if ds.ho_sha != req["heldout_data_sha256"]:
        raise SystemExit(f"{a.heldout_data}: sha256 {ds.ho_sha} != the run's {req['heldout_data_sha256']}")
    if ds.perm_sha != req["perm_sha256"]:
        raise SystemExit(f"permutation sha {ds.perm_sha} != the run's {req['perm_sha256']}")
    if [g[0]["group"] for g in ds.tr_sub] != list(req["train_subset_group_ids"]):
        raise SystemExit("training subset differs from the run's")
    missing = [r["i"] for r in ds.trows if r["entry"] is None]
    if missing:
        raise SystemExit(f"training-subset rows without an entry on this host: {missing[:10]} ({len(missing)})")
    if a.train_bindings is not None:
        allowed = json.loads(Path(a.train_bindings).read_text())
    elif req.get("train_bindings"):
        allowed = req["train_bindings"]
    else:
        raise SystemExit("no allowed binding list: pass --train-bindings")
    read_dirs = sorted({str(r["entry"]) for r in ds.hrows + ds.trows})
    trec = T.verify_training_entries(read_dirs, allowed, boundary=model.boundary)
    lora, scale, ad = load_adapter(run_dir, ck, step, req, model, sites, bool(ra.get("comp_wkv")))
    batch = a.read_batch if a.read_batch is not None else int(ra["read_batch"])
    reader = B.Reader(dd, model, batch, log)
    ref_dir = a.ref_dir if a.ref_dir is not None else (str(rdir / "ref") if (rdir / "ref").is_dir() else None)
    ref, reused = B.compute_references(reader, lora, rdir, ref_dir, chip, ds, B.entry_shas(read_dirs))
    rd = B.full_read(reader, lora, scale, ds, ref, dd, step)
    if step == 0:
        B.step0_check(rd, len(ds.hrows))  # fail closed: nothing is written
    else:
        B.add_nll_drop(rd, nll0)
    rd.update(reader_host=host, reader_chip=chip, offpath=True,
              offpath_meta={"run_dir": str(run_dir), "request_source": req["source"], "adapter": ad, "scale": scale,
                            "ref_reused": reused, "ref_dir": str(rdir / "ref"), "tier": tier,
                            "reader": {"batch": reader.batch, "mode": reader.mode, "checks": reader.checks},
                            "entries_mix": trec["mix"], "step0_file": None if step == 0 else str(f0)})
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_text(json.dumps(rd, indent=1, default=float))
    os.replace(tmp, dest)
    log(dict(B.read_log_record(rd), offpath=True, reader_chip=chip, reader_host=host, out=str(dest)))
    return dest


if __name__ == "__main__":
    main()
