"""vLLM general plugin. Registers the looped class UNDER THE STOCK ARCHITECTURE NAME `DeepseekV41ForCausalLM`: vLLM keys
the Engram config, kernel/indexer defaults, tokenizer mode and more on that exact string (config/engram.py,
config/vllm.py, config/model.py, models/config.py), so a new name would not even construct. With
VLLM_LOOPED_DSV41_EXPORT unset the class is the stock model, untouched. Lazy string import: no CUDA in the parent.
"""
from __future__ import annotations

ARCH = "DeepseekV41ForCausalLM"


def register() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCH, "vllm_looped_dsv41.model:LoopedDeepseekV41ForCausalLM")
