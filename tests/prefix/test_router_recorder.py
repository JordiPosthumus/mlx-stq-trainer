"""The M1c router recorder must fire through dsv41.block.TapedGate (the wrapper block.Layer puts around every gate).
Needs the dsv41 spec on sys.path: DSV41_SPEC=/path/to/spec (skipped otherwise)."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
SPEC = os.environ.get("DSV41_SPEC")
pytestmark = pytest.mark.skipif(not SPEC, reason="set DSV41_SPEC to the dsv41 spec checkout")


def test_select_patch_fires_through_tapedgate():
    sys.path.insert(0, os.path.expanduser(SPEC))
    from dsv41 import moe as moe_mod
    from dsv41.block import TapedGate
    torch.manual_seed(0)
    gate = moe_mod.DeepSeekGate(torch.randn(16, 8), torch.zeros(16), top_k=2)
    seen = []
    orig = moe_mod.DeepSeekGate.select
    # the same patch cpu_spec_ref.py installs
    moe_mod.DeepSeekGate.select = lambda self, scores: (lambda i: (seen.append(i), i)[1])(orig(self, scores))
    old_call = moe_mod.DeepSeekGate.__call__
    called_inner_call = []
    moe_mod.DeepSeekGate.__call__ = lambda self, x: (called_inner_call.append(1), old_call(self, x))[1]
    try:
        x = torch.randn(5, 8)
        _, idx = TapedGate(gate)(x)
    finally:
        moe_mod.DeepSeekGate.select, moe_mod.DeepSeekGate.__call__ = orig, old_call
    assert not called_inner_call, "TapedGate now calls DeepSeekGate.__call__; the old patch point would work again"
    assert len(seen) == 1 and torch.equal(seen[0], idx)
