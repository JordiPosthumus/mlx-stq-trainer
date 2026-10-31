"""M1b exact gate: embedding rows dequantized by the prefix builder (MLX CPU stream) are byte-identical to the spec
(dsv41.stq_pack.affine_dequant) for all 129,280 vocab rows — golden per-4096-row sha256 computed from the spec on
the Studio (fixtures/embed_spec_chunks.json). Also records that the GPU stream is NOT identical (fused multiply-add),
which is why the builder dequantizes embeddings on mx.cpu."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
GLOBALS = Path(os.environ.get("STQ_GLOBALS", "~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw/"
                              "model-globals.safetensors")).expanduser()


def test_embed_rows_bit_exact_vs_spec_cpu_stream():
    if not GLOBALS.exists():
        pytest.skip(f"missing {GLOBALS}")
    import mlx.core as mx
    from exl3_mlx.prefix.embed import EmbedTable
    spec = json.loads((Path(__file__).parent / "fixtures" / "embed_spec_chunks.json").read_text())
    t = EmbedTable(GLOBALS)
    for k, i in enumerate(range(0, spec["rows"], spec["chunk"])):
        x = t.rows(np.arange(i, min(i + spec["chunk"], spec["rows"])))
        assert hashlib.sha256(np.array(x.view(mx.int16)).tobytes()).hexdigest() == spec["sha"][k], f"chunk {k}"


def test_gpu_stream_dequant_differs_so_cpu_is_required():
    if not GLOBALS.exists():
        pytest.skip(f"missing {GLOBALS}")
    import mlx.core as mx
    from exl3_mlx.prefix.embed import EmbedTable
    spec = json.loads((Path(__file__).parent / "fixtures" / "embed_spec_chunks.json").read_text())
    t = EmbedTable(GLOBALS)
    with mx.stream(mx.gpu):
        y = mx.dequantize(t.w[:4096], t.s[:4096], t.b[:4096], group_size=64, bits=4)
        mx.eval(y)
    # If this ever becomes equal on some host/MLX version, the CPU-stream rule can be revisited, not silently relied on.
    assert hashlib.sha256(np.array(y.view(mx.int16)).tobytes()).hexdigest() != spec["sha"][0]
