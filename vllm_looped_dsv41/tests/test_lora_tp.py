"""The row-parallel LoRA delta under simulated tensor parallelism equals the full-input LoRA (CPU, no vLLM)."""
import torch

from vllm_looped_dsv41 import lora as LR
from vllm_looped_dsv41.ops import lora_delta


def test_row_parallel_delta_matches_full(monkeypatch):
    torch.manual_seed(0)
    ws, k, r, out = 4, 24, 3, 10
    x = torch.randn(5, ws * k).bfloat16()
    a, b = torch.randn(ws * k, r), torch.randn(r, out)
    full = lora_delta(x, a, b, 2.0)
    # u summed over ranks = the all-reduce
    u_sum = sum(x[:, q * k:(q + 1) * k].float() @ a[q * k:(q + 1) * k] for q in range(ws))
    monkeypatch.setattr(LR, "_all_reduce", lambda u: u_sum)
    for reduces in (True, False):
        parts = []
        for q in range(ws):
            monkeypatch.setattr(LR, "_tp", lambda q=q: (q, ws))
            parts.append(LR._row_parallel_delta(x[:, q * k:(q + 1) * k], a, b, 2.0, reduces))
        if reduces:  # every rank adds the full delta to its (already reduced) output
            for p in parts:
                assert torch.allclose(p, full, rtol=1e-5, atol=1e-4)
        else:  # partials: rank 0 carries the delta, the later all-reduce sums it once
            assert torch.allclose(sum(parts), full, rtol=1e-5, atol=1e-4)
            assert all(torch.count_nonzero(p) == 0 for p in parts[1:])


def test_row_parallel_delta_rejects_a_wrong_shard(monkeypatch):
    monkeypatch.setattr(LR, "_tp", lambda: (0, 4))
    try:
        LR._row_parallel_delta(torch.randn(2, 5), torch.randn(24, 2), torch.randn(2, 3), 1.0, True)
    except ValueError:
        return
    raise AssertionError("a shard mismatch must raise")
