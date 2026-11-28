#!/usr/bin/env python3
"""V2 (trainer vs sushi --loop): the looped trainer's logits on rows with cached boundary-20 entries, and the prompts
file that makes `sushi kld capture` score the same tokens, so tools/loop_v2_compare.py can read KLD / top-1 per
position at T = 1, 2, 3.

    MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh loop-v2-dump -- python tools/loop_dump_logits.py \
        --pack <view> --entries <entries root> --items <items.jsonl with input_ids + loss_start> \
        --ckpt runs/loop-sft/ckpt/step-000600 --depths 1,2,3 --limit 4 --max-positions 128 --out runs/loop-v2

Writes <out>/prompts.jsonl ({"id", "prompt_ids": input_ids[:loss_start], "continuation_ids": the next n targets})
and <out>/T<t>/<id>.f32 (n x vocab f32, row k = the logits after prompt + continuation[:k], i.e. predicting
continuation[k]; exl3_mlx.loop._logits: bf16 head GEMM widened), plus meta.json. The forward is LoopModel.final_states
(the trainer's own chain over layers 21-39, the stem layout: T = 1 is the stock model unless the checkpoint is a
control run). --loop-cd OMEGA[:first|prev] also writes <out>/T<t>cd/ at every depth t >= 2 with eval-only LoopCD-Hidden
(LoopModel.loop_cd_omega / loop_cd_ref; sushi --loopcd-omega / --loopcd-ref) from the same model load.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
from exl3_mlx import block  # noqa: E402
from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
from exl3_mlx.hc import final_collapse  # noqa: E402

LAYERS = range(21, 40)


def item_rows(items, idx, max_positions):
    rows, prompts = [], []
    for k, it in enumerate(items):
        ids, ls = [int(x) for x in it["input_ids"]], int(it["loss_start"])
        n = min(len(ids) - ls, max_positions)
        if n < 1:
            raise SystemExit(f"item {it.get('id', k)}: nothing after loss_start")
        ids = ids[:ls + n]  # the entry covers input_ids[:-1] of the cached row; a shorter row reads its prefix
        key = T.tokens_hex([int(x) for x in it["input_ids"]][:-1])
        if key not in idx:
            raise SystemExit(f"item {it.get('id', k)}: no cached boundary-20 entry; run the producer first")
        rows.append({"entry": idx[key], "input_ids": [int(x) for x in it["input_ids"]], "loss_start": ls, "i": k,
                     "n": n})
        prompts.append({"id": str(it.get("id", f"item-{k:03d}")), "prompt_ids": ids[:ls], "continuation_ids": ids[ls:]})
    return rows, prompts


def logits_rows(model, h, pre, row):
    hidden = final_collapse(h, pre, model.norm, model.cfg["rms_norm_eps"])
    ls, n = row["loss_start"], row["n"]
    out = LP._logits(hidden[ls - 1:ls - 1 + n], model.head)
    mx.eval(out)
    return np.array(out, np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--entries", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--ckpt", required=True, help="ckpt/step-N holding loop/ (the checkpoint the export came from)")
    ap.add_argument("--depths", default="1,2,3")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--max-positions", type=int, default=128)
    ap.add_argument("--zero", action="store_true", help="every gate and LoRA B at zero (the --zero export's model)")
    ap.add_argument("--loop-cd", default="", help="OMEGA[:first|prev]: also dump T<t>cd/ with LoopCD at t >= 2")
    ap.add_argument("--batch", type=int, default=1, help="rows per layer-major forward (each pays the expert decode once;"
                                                          " the logits do not depend on the grouping)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = [json.loads(x) for x in Path(a.items).read_text().splitlines() if x.strip()][:a.limit or None]
    idx = T.index_entries(*[Path(r) for r in a.entries.split(",")])
    rows, prompts = item_rows(items, idx, a.max_positions)
    (out / "prompts.jsonl").write_text("".join(json.dumps(p) + "\n" for p in prompts))
    loop_dir = Path(a.ckpt) / "loop"
    spec, loop = LP.load_loop(loop_dir, block.SITES)
    lcfg = json.loads((loop_dir / "loop_config.json").read_text())
    tcfg = lcfg.get("training", {}).get("cfg", {})
    scale = float(tcfg.get("scale", 2.0))
    if a.zero:
        loop = dict(LP.zero_loop(loop))
        for part in ("core_lora", "coda_lora"):
            loop[part] = {L: {s: (x, y * 0) for s, (x, y) in d.items()} for L, d in loop[part].items()}
    t0 = time.perf_counter()
    model = LP.LoopModel(a.pack, spec, layers=LAYERS, boundary=20, frozen_spec_layers=(20,))
    model.set_loop(loop)
    model.control = bool(tcfg.get("control", False))
    none = {L: {} for L in model.layers}
    print(json.dumps({"event": "loaded", "s": round(time.perf_counter() - t0, 1), "rows": len(rows)}), flush=True)
    depths = [int(x) for x in a.depths.split(",") if x]
    cd_omega, _, cd_ref = a.loop_cd.partition(":")
    cd = (float(cd_omega), cd_ref or "prev") if a.loop_cd else None
    if cd is not None:
        LP.loop_cd_pass(cd[0], cd[1], 2)  # refuses a bad reference before any forward
    arms = [(t, None) for t in depths] + [(t, cd) for t in depths if cd is not None and t >= 2]
    vocab = None
    for t, c in arms:
        if model.control and t != 1:
            raise SystemExit("a control checkpoint runs at T = 1 only")
        model.passes = t
        model.loop_cd_omega, model.loop_cd_ref = c if c is not None else (0.0, "prev")
        d = out / (f"T{t}cd" if c is not None else f"T{t}")
        d.mkdir(exist_ok=True)
        for b0 in range(0, len(rows), max(1, a.batch)):
            br, bp = rows[b0:b0 + max(1, a.batch)], prompts[b0:b0 + max(1, a.batch)]
            hs, pres = model.final_states(br, none, scale)
            for r, p, h, pre in zip(br, bp, hs, pres):
                lg = logits_rows(model, h, pre, r)
                lg.tofile(d / f"{p['id']}.f32")
                vocab = int(lg.shape[1])
                print(json.dumps({"T": t, "loop_cd": c, "id": p["id"], "n": int(lg.shape[0]), "vocab": int(lg.shape[1]),
                                  "peak_gib": round(mx.get_peak_memory() / 2**30, 1)}), flush=True)
    (out / "meta.json").write_text(json.dumps({"ckpt": str(a.ckpt), "loop_sha256": lcfg["loop_sha256"], "zero": a.zero,
                                               "depths": depths, "vocab": vocab, "lora_round": block.LORA_ROUND[0], "scale": scale,
                                               "control": model.control, "items": a.items, "limit": a.limit,
                                               "max_positions": a.max_positions,
                                               "loop_cd": {"omega": cd[0], "ref": cd[1]} if cd else None},
                                              indent=1) + "\n")


if __name__ == "__main__":
    main()
