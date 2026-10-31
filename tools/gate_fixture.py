"""Trainer-side fixture for the sushi FAITHFUL gate of an MLX-trained adapter (format of the 3090's gate-rft1s81
trainer.json): for each row of a sushi kld fixture (prompt_tokens + 128 forced generated tokens), the per-token
log-probs of the forced tokens with the adapter OFF (lora_scale 0) and ON (alpha/rank), from the MLX trainer's own
forward in the production regime (bf16 boundaries, non-NAX g16s, exact dense bf16 head):
  lp_*_bf16: the trainer's loss logits (bf16 head GEMM, fp32 accumulation, rounded to bf16, widened);
  lp_*_f32 : the same hidden times the head in fp32 without the bf16 logit rounding;
  kl_sushi_vs_trainer_off / top1: sushi's logits.f32 vs the trainer's bf16 logits, adapter off.
  python tools/gate_fixture.py --pack <pack> --entries <dir> --producer dsv41-cpu --fixture ~/.sushi/runs/stq-trainer-parity
         --adapter <export dir> --out <gate-fixture dir>"""
import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "bench"))
import benchlib  # noqa: E402
from exl3_mlx import block  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
from exl3_mlx.hc import final_collapse  # noqa: E402
from exl3_mlx.precision import require_tier_a  # noqa: E402

VOCAB = 129280


def read_ids(p):
    return [int(x) for x in Path(p).read_text().replace("\n", ",").split(",") if x.strip()]


def logprobs(model, row, lora, scale, chunk=32):
    h39, pre39, _, _ = model.forward(row, lora, scale, keep=False)
    hidden = final_collapse(h39, pre39, model.norm, model.cfg["rms_norm_eps"])
    s_len = len(row["input_ids"]) - 1
    rows = hidden[row["loss_start"] - 1:s_len]
    tg = mx.array(np.asarray(row["input_ids"][row["loss_start"]:], np.int32))
    out = {"bf16": [], "f32": []}
    logits_b = []
    head32 = None
    for r0 in range(0, rows.shape[0], chunk):
        x = rows[r0:r0 + chunk]
        lb = (x @ model.head.T).astype(mx.float32)
        if head32 is None:
            head32 = model.head.astype(mx.float32)
        lf = x.astype(mx.float32) @ head32.T
        t = tg[r0:r0 + chunk, None]
        for tag, lg in (("bf16", lb), ("f32", lf)):
            lp = mx.take_along_axis(lg, t, axis=-1)[:, 0] - mx.logsumexp(lg, axis=-1)
            mx.eval(lp)
            out[tag].append(np.array(lp, np.float64))
        mx.eval(lb)
        logits_b.append(np.array(lb, np.float32))
    return {k: np.concatenate(v) for k, v in out.items()}, np.concatenate(logits_b)


def kl_top1(sushi_logits, trainer_logits):
    def logsm(z):
        z = z.astype(np.float64)
        z = z - z.max(-1, keepdims=True)
        return z - np.log(np.exp(z).sum(-1, keepdims=True))
    ls, lt = logsm(sushi_logits), logsm(trainer_logits)
    kl = float((np.exp(ls) * (ls - lt)).sum(-1).mean())
    top1 = float((sushi_logits.argmax(-1) == trainer_logits.argmax(-1)).mean())
    return kl, top1


def main():
    ap = argparse.ArgumentParser()
    for k in ("pack", "entries", "producer", "fixture", "adapter", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    tier = require_tier_a()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    logf = (out / "trainer.log").open("w")

    def say(x):
        print(x, flush=True)
        logf.write(x + "\n")
        logf.flush()
    env = benchlib.environment(TREE)
    fx = Path(a.fixture).expanduser()
    base = json.loads((fx / "baseline.json").read_text())
    cfg = json.loads((Path(a.adapter) / "adapter_config.json").read_text())
    scale = cfg["alpha"] / cfg["rank"]
    sites = tuple(s for s in block.SITES if T.TARGET_OF[s] in cfg.get("targets", ["wq_a", "wo_b"]))
    idx = T.index_entries(a.entries)
    rows = []
    for p in base["prompts"]:
        d = fx / p["dir"]
        prompt, gen = read_ids(d / "prompt_tokens.txt"), read_ids(d / "generated_tokens.txt")
        ids = prompt + gen
        key = T.tokens_hex(ids[:-1])
        if key not in idx:
            raise SystemExit(f"{p['dir']}: no prefix entry for its {len(ids) - 1} key tokens in {a.entries}")
        rows.append({"i": len(rows), "input_ids": ids, "loss_start": len(prompt), "entry": idx[key], "p": p, "d": d})
    receipt = T.verify_entries([r["entry"] for r in rows], a.producer)
    say(f"entries ok: {receipt}")
    model = T.Model(a.pack)
    tensors = T.load_tensors(Path(a.adapter) / "adapter.safetensors")
    lora = T.tensors_to_lora(tensors, model.layers, sites)
    say(f"adapter {a.adapter} sha {cfg['adapter_sha256'][:16]} rank {cfg['rank']} alpha {cfg['alpha']} scale {scale} "
        f"sites {sites}; regime {env.get('MLX_METAL_GPU_ARCH')} mlx {env.get('mlx')} os {env.get('os_build')}")
    prompts, pooled = [], {k: [] for k in ("off_bf16", "on_bf16", "off_f32", "on_f32")}
    for r in rows:
        n = len(r["input_ids"]) - r["loss_start"]
        t0 = time.perf_counter()
        off, logits_off = logprobs(model, r, lora, 0.0)
        t_off = time.perf_counter() - t0
        t0 = time.perf_counter()
        on, _ = logprobs(model, r, lora, scale)
        t_on = time.perf_counter() - t0
        sushi = np.fromfile(r["d"] / "logits.f32", dtype="<f4").reshape(n, VOCAB)
        kl, top1 = kl_top1(sushi, logits_off)
        rec = {"dir": r["p"]["dir"], "prompt_tokens": r["loss_start"], "positions": n,
               "sushi_fixture_nll": r["p"].get("strict_nll_mean"),
               "lp_off_bf16": off["bf16"].tolist(), "nll_off_bf16": float(-off["bf16"].mean()),
               "kl_sushi_vs_trainer_off": kl, "top1_sushi_vs_trainer_off": top1,
               "lp_off_f32": off["f32"].tolist(), "nll_off_f32": float(-off["f32"].mean()), "seconds_off": t_off,
               "lp_on_bf16": on["bf16"].tolist(), "nll_on_bf16": float(-on["bf16"].mean()),
               "lp_on_f32": on["f32"].tolist(), "nll_on_f32": float(-on["f32"].mean()), "seconds_on": t_on,
               "delta_bf16": float(-on["bf16"].mean() + off["bf16"].mean()),
               "delta_f32": float(-on["f32"].mean() + off["f32"].mean())}
        prompts.append(rec)
        for k, v in (("off_bf16", off["bf16"]), ("on_bf16", on["bf16"]), ("off_f32", off["f32"]), ("on_f32", on["f32"])):
            pooled[k].append(v)
        say(json.dumps({k: v for k, v in rec.items() if not k.startswith("lp_")}))
    P = {k: float(-np.concatenate(v).mean()) for k, v in pooled.items()}
    res = {"adapter": str(Path(a.adapter).resolve()), "adapter_sha256": cfg["adapter_sha256"], "scales": [scale],
           "trainer": "mlx-stq-trainer exl3_mlx.stqtrain (production regime: bf16 boundaries, non-NAX, exact bf16 head)",
           "entries": receipt, "env": env, "tier": tier, "prompts": prompts,
           "pooled_nll_off_bf16": P["off_bf16"], "pooled_nll_on_bf16": P["on_bf16"],
           "pooled_delta_bf16": P["on_bf16"] - P["off_bf16"], "pooled_nll_off_f32": P["off_f32"],
           "pooled_nll_on_f32": P["on_f32"], "pooled_delta_f32": P["on_f32"] - P["off_f32"],
           "pooled_kl_sushi_vs_trainer_off": float(np.mean([p["kl_sushi_vs_trainer_off"] for p in prompts]))}
    (out / "trainer.json").write_text(json.dumps(res, indent=1, default=str))
    say(json.dumps({k: v for k, v in res.items() if k.startswith("pooled")}, indent=1))


if __name__ == "__main__":
    main()
