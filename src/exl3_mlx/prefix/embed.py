"""Embedding rows for the prefix builder: the STQ pack's MLX affine 4-bit triple embed.{weight,scales,biases}
(group 64) dequantized as bf16(bf16(scale*q) + bias) — the spec (dsv41/stq_pack.affine_dequant) declares this
bit-identical to mx.dequantize on MLX's CPU stream, so rows are dequantized on mx.cpu (a GPU stream may fuse the
multiply-add and skip the intermediate bf16 rounding). Byte equality is a test (tests/prefix/test_embed_spec.py)."""
from __future__ import annotations

import mlx.core as mx
import numpy as np


class EmbedTable:
    def __init__(self, globals_path, hidden_size: int = 5120):
        # STABLE raw access (exl3_mlx.stq.st_read/st_header). NOT read_tensor: it widens every tensor to fp32,
        # which is lossy for the U32 code words.
        from exl3_mlx.stq import st_header, st_read
        hdr = st_header(str(globals_path))[1]
        if (hdr["embed.weight"]["dtype"], hdr["embed.scales"]["dtype"], hdr["embed.biases"]["dtype"]) != (
                "U32", "BF16", "BF16"):
            raise ValueError("unexpected embed triple dtypes")
        w = np.asarray(st_read(str(globals_path), "embed.weight")).view(np.uint32).reshape(hdr["embed.weight"]["shape"])
        s = np.asarray(st_read(str(globals_path), "embed.scales")).view(np.uint16).reshape(hdr["embed.scales"]["shape"])
        b = np.asarray(st_read(str(globals_path), "embed.biases")).view(np.uint16).reshape(hdr["embed.biases"]["shape"])
        self.w = mx.array(w)
        self.s = mx.array(s).view(mx.bfloat16)
        self.b = mx.array(b).view(mx.bfloat16)
        self.bits = self.w.shape[1] * 32 // hidden_size
        self.group = hidden_size // self.s.shape[1]
        if self.bits != 4 or self.group != 64:
            raise ValueError(f"unexpected embed quantization bits={self.bits} group={self.group}")

    def rows(self, ids) -> mx.array:
        """bf16 [len(ids), hidden] for token ids (any int array), dequantized on the CPU stream."""
        ids = mx.array(np.asarray(ids, dtype=np.int64).reshape(-1).astype(np.int32))
        with mx.stream(mx.cpu):
            out = mx.dequantize(self.w[ids], self.s[ids], self.b[ids], group_size=self.group, bits=self.bits)
            mx.eval(out)
        if out.dtype != mx.bfloat16:
            raise ValueError(f"embed dequant produced {out.dtype}, expected bfloat16")
        return out
