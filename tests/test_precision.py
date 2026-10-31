"""Tier A precision guard: the default GPU must do fp32 matmuls at full precision (on M5-family GPUs this requires
MLX_METAL_GPU_ARCH=applegpu_g16s; the NAX kernels are ~9e-4 rel off)."""
import pytest

from exl3_mlx.precision import TIER_A_MAX_REL, fp32_matmul_rel_err, require_tier_a


@pytest.mark.gpu
def test_fp32_matmul_is_tier_a_precise():
    assert fp32_matmul_rel_err() <= TIER_A_MAX_REL


@pytest.mark.gpu
def test_require_tier_a_returns_evidence():
    info = require_tier_a()
    assert info["fp32_matmul_rel_err"] <= TIER_A_MAX_REL and info["arch"]
