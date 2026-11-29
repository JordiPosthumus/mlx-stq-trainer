"""override_query_fuse: a live per-pass bool over upstream's cached_property, composable, stock value kept."""
from functools import cached_property

import torch

from vllm_looped_dsv41.lora import override_query_fuse


class FakeAttn(torch.nn.Module):
    calls = 0

    @cached_property
    def _can_fuse_query_quant(self) -> bool:
        FakeAttn.calls += 1
        return True

    def forward_uses(self):
        return self._can_fuse_query_quant  # read as a bool, like attention.py:879


def test_live_override_and_composition():
    a, b = FakeAttn(), FakeAttn()
    assert a._can_fuse_query_quant is True  # cached upstream value
    state = {"p": 0}
    override_query_fuse(a, lambda orig: False if state["p"] >= 1 else orig)
    assert a.forward_uses() is True
    state["p"] = 1
    assert a.forward_uses() is False
    state["p"] = 0
    assert a.forward_uses() is True
    override_query_fuse(a, lambda orig: False)  # test mode composed on top
    assert a.forward_uses() is False
    assert type(b) is FakeAttn and b.forward_uses() is True  # other instances untouched
    assert isinstance(a, FakeAttn)
