"""DeepSeek-V4.1 chat rows for the loop trainer and its reads: the release encoding's single-turn text path as sushi
pins it (src/fixtures/dsv41_chat_template.jinja, transcribed from the release's encoding/encoding.py):

  chat (thinking off):  <bos><|User|>{prompt}<|Assistant|></think>{answer}<eos>
  thinking:             <bos><|System|>Reasoning Effort: {N} (range 1-100, the higher the value, the more thorough the
                        reasoning)\\n\\n<|User|>{prompt}<|Assistant|><think>{reasoning}</think>{answer}<eos>

The supervised span starts right after the assistant opener (</think> for chat, <think> for thinking). Before training
on a new pack or encoder, compare a few rendered rows against sushi's `tests/dsv41/dump_dsv41_template_cases.py`.

Effort (looped-Qwen v3 lesson, Fix 2): tag a thinking row by the TOKEN length of its reasoning, never by characters,
and never tag short traces with a high effort (that taught looped Qwen to stop thinking early at xhigh).
"""
from __future__ import annotations

BOS, EOS = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"
SYSTEM, USER, ASSISTANT = "<｜System｜>", "<｜User｜>", "<｜Assistant｜>"
THINK_START, THINK_END = "<think>", "</think>"
EFFORT = {"low": 50, "medium": 62, "high": 75, "xhigh": 87, "max": 100}


def effort_line(n):
    return f"Reasoning Effort: {int(n)} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"


def effort_for_think_tokens(n_tokens, *, low_max=2048, high_max=8192):
    """low (< 2k reasoning tokens), high (2k-8k), max (>= 8k): the release's three words, bucketed by tokens."""
    if n_tokens < low_max:
        return EFFORT["low"]
    if n_tokens < high_max:
        return EFFORT["high"]
    return EFFORT["max"]


def prompt_text(prompt, *, thinking, effort=None, system=None):
    """Everything up to and including the assistant opener."""
    head = BOS
    if thinking or system:
        head += SYSTEM
        if thinking:
            head += effort_line(EFFORT["high"] if effort is None else effort)
        if system:
            head += system
    return head + USER + str(prompt) + ASSISTANT + (THINK_START if thinking else THINK_END)


def continuation_text(answer, *, reasoning=None):
    """The supervised continuation (the EOS token is appended by the caller as an id)."""
    if reasoning is not None:
        return str(reasoning) + THINK_END + str(answer)
    return str(answer)


class Encoder:
    """tokenizers.Tokenizer over the pack's tokenizer.json; special tokens are matched inside the text."""

    def __init__(self, path):
        from pathlib import Path

        from tokenizers import Tokenizer
        p = Path(path)
        self.path = p / "tokenizer.json" if p.is_dir() else p
        self.tok = Tokenizer.from_file(str(self.path))
        self.eos = self.single(EOS)
        self.think_end = self.single(THINK_END)
        self.think_start = self.single(THINK_START)

    def ids(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def single(self, text):
        ids = self.ids(text)
        if len(ids) != 1:
            raise ValueError(f"{text!r} is not one token: {ids}")
        return ids[0]

    def row(self, prompt, answer, *, reasoning=None, effort=None, system=None):
        """(input_ids, loss_start, info): the full row with EOS; loss_start = first supervised position; info has
        think_end (index of the </think> id in input_ids, thinking rows) and think_tokens."""
        thinking = reasoning is not None
        r_ids = self.ids(str(reasoning)) if thinking else []
        if thinking and effort is None:
            effort = effort_for_think_tokens(len(r_ids))
        p_ids = self.ids(prompt_text(prompt, thinking=thinking, effort=effort, system=system))
        if p_ids[-1] != (self.think_start if thinking else self.think_end):
            raise ValueError("prompt does not end in the assistant opener")
        c_ids = r_ids + [self.think_end] + self.ids(str(answer)) if thinking else self.ids(str(answer))
        ids = p_ids + c_ids + [self.eos]
        info = {"mode": "think" if thinking else "direct", "effort": effort, "think_tokens": len(r_ids),
                "think_end": len(p_ids) + len(r_ids) if thinking else None}
        return ids, len(p_ids), info
