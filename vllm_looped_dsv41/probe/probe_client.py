#!/usr/bin/env python3
"""Probe client: run fixed prompts through a vLLM server and record (a) greedy decode with per-token logprobs and
(b) the same text re-scored in one prefill (prompt_logprobs). `compare` checks the probe gates.

  probe_client.py run --server URL --model NAME --out arm.json
  probe_client.py compare --dir results/      -> prints the gates, exit 1 if any fails
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

# short, medium, 1.2k (spans 256-token prefill chunks), 2.1k (TP>1 Hopper splits fused wq_a/wkv by tokens at >= 2048)
PROMPTS = [list(range(1000, 1000 + n)) for n in (7, 150)] + [[(i * 7919) % 120000 + 300 for i in range(n)]
                                                        for n in (1200, 2100)]
GEN = 48


def post(server, body):
    req = urllib.request.Request(f"{server}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def run(a):
    out = []
    for p in PROMPTS:
        g = post(a.server, {"model": a.model, "prompt": p, "max_tokens": GEN, "temperature": 0.0, "logprobs": 5,
                            "ignore_eos": True, "return_token_ids": True})["choices"][0]
        toks = g.get("token_ids") or []
        lps = g["logprobs"]["token_logprobs"]
        if len(toks) != len(lps):
            raise SystemExit(f"no token ids returned ({len(toks)} vs {len(lps)}); need return_token_ids")
        s = post(a.server, {"model": a.model, "prompt": p + toks, "max_tokens": 1, "temperature": 0.0,
                            "prompt_logprobs": 0})["choices"][0]["prompt_logprobs"]
        pre = [float(s[len(p) + j][str(t)]["logprob"]) for j, t in enumerate(toks)]
        plp = [float(s[j][str(t)]["logprob"]) for j, t in enumerate(p) if j > 0]
        out.append({"prompt_len": len(p), "tokens": toks, "decode_lp": lps, "prefill_lp": pre, "prompt_lp": plp})
    Path(a.out).write_text(json.dumps(out) + "\n")
    print(f"{a.out}: {len(out)} prompts")


def load(d, name):
    f = Path(d) / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def same(x, y):
    return all(a["tokens"] == b["tokens"] and a["decode_lp"] == b["decode_lp"] for a, b in zip(x, y))


def maxdiff(x):
    """decode vs one-shot prefill of the same text: the pass-2 cache test (aliasing breaks decode, not prefill)."""
    return max(abs(u - v) for r in x for u, v in zip(r["decode_lp"], r["prefill_lp"]))


def prompt_diff(x, y):
    """prompt-token logprobs of two servers on identical inputs."""
    return max(abs(u - v) for a, b in zip(x, y) for u, v in zip(a["prompt_lp"], b["prompt_lp"]))


def compare(a):
    names = ("stock", "loop_T1", "mat_T1_identity", "mat_T2_identity", "loop_T2_identity", "loop_T2_core_only",
             "loop_T2_random", "loop_T2_random_chunk")
    R = {n: load(a.dir, n) for n in names}
    missing = [n for n in names if R[n] is None]
    if missing:
        print("missing arms:", missing)
        sys.exit(1)
    floor = maxdiff(R["stock"])
    tol = max(5 * floor, 0.02)
    v = [x for r in R["stock"] for x in r["prompt_lp"]]
    mu = sum(v) / len(v)
    lp_std = (sum((x - mu) ** 2 for x in v) / len(v)) ** .5  # near-uniform logits (unscaled dummy weights) give ~0
    print(f"stock: decode-vs-prefill floor {floor:.3g}; prompt logprob std {lp_std:.3g} (dummy weights must give "
          f"real logits: expect >> 0.1); tolerance {tol:.3g}")
    d_rand, d_chunk = maxdiff(R["loop_T2_random"]), maxdiff(R["loop_T2_random_chunk"])
    pc = prompt_diff(R["loop_T2_random"], R["loop_T2_random_chunk"])
    core_moved = prompt_diff(R["loop_T2_identity"], R["loop_T2_core_only"])
    print(f"loop T2 random: decode-vs-prefill {d_rand:.3g}; chunked {d_chunk:.3g}; chunked vs unchunked prompt {pc:.3g}; "
          f"core-only vs identity prompt diff {core_moved:.3g}")
    gates = [
        ("probe weights give real logits (prompt logprob std > 0.5)", lp_std > 0.5),
        ("plugin at depth 1 == stock, bit for bit", same(R["stock"], R["loop_T1"])),
        ("identity export: depth 2 == depth 1 (materialized pass 0), bit for bit",
         same(R["mat_T1_identity"], R["mat_T2_identity"])),
        ("core LoRA turns on in pass >= 1 (core-only vs identity at depth 2 differ by > tolerance)", core_moved > tol),
        ("random export changes the output vs stock", prompt_diff(R["stock"], R["loop_T2_random"]) > tol),
        ("loop decode == its own prefill (pass-2 caches)", d_rand <= tol),
        ("chunked prefill (256-token chunks): decode == prefill", d_chunk <= tol),
        ("chunked prefill == unchunked on prompt tokens", pc <= tol),
    ]
    ok = True
    for name, g in gates:
        print(("PASS " if g else "FAIL ") + name)
        ok &= g
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--server", default="http://127.0.0.1:8000")
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--dir", required=True)
    a = ap.parse_args()
    {"run": run, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
