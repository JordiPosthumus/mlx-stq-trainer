"""Producer-mixing guard (review F3/F4). Rules:
- ONE producer and ONE binding per comparison by default: any reader built over several cache directories refuses
  at coverage time if they carry more than one (producer, binding_sha256), and refuses again inside get() on the
  first entry of a second producer/binding (defence in depth: a directory can gain entries after coverage).
- Mixing is possible only with allow_mixed=True, which is recorded (contract), and never implied by accepting a
  producer.
- Group composition: entries whose receipt records group_size != 1 are refused for MEASUREMENT use (require_group1),
  and a receipt without group fields counts as unknown (refused when group-1 is required) — the 3090's dsv41-cuda
  receipts carry no group field, so for those the caller must supply a ledger (out of scope here). Exception: a
  receipt whose numerics say {"per_sequence": true} (bytes proven independent of the group, e.g. dsv41-cpu with
  layer_major_step(batched=False)) is accepted at any group size (coordinator decision 2026-10-31).
"""
from __future__ import annotations

import json
from pathlib import Path

from .writer import entry_name


class MixingRefused(ValueError):
    pass


class GuardedCaches:
    def __init__(self, directories, *, allow_mixed=False, require_group1=False):
        self.dirs = [Path(d).expanduser() for d in directories]
        self.allow_mixed, self.require_group1 = allow_mixed, require_group1
        self.bindings = {}
        for d in self.dirs:
            rec = json.loads((d / "binding.json").read_text())
            b = rec["binding"]
            import hashlib
            from .writer import canonical
            self.bindings[d] = (b.get("producer"), hashlib.sha256(canonical(b)).hexdigest())
        if len(set(self.bindings.values())) > 1 and not allow_mixed:
            raise MixingRefused(f"refusing to read prefix caches of more than one producer/binding: "
                                f"{sorted(set(self.bindings.values()))} (pass allow_mixed explicitly)")
        self.served = set()

    def locate(self, tokens) -> Path:
        name = entry_name(tokens)
        for d in self.dirs:
            if (d / name / "entry.json").exists():
                return d / name
        raise KeyError(name)

    def get_receipt(self, tokens) -> dict:
        path = self.locate(tokens)
        r = json.loads((path / "entry.json").read_text())
        ident = (r.get("producer", "mlx"), r["binding_sha256"])
        self.served.add(ident)
        if len(self.served) > 1 and not self.allow_mixed:
            raise MixingRefused(f"second producer/binding served in one reader: {sorted(self.served)}")
        per_sequence = (r.get("numerics") or {}).get("per_sequence") is True
        if self.require_group1 and r.get("group_size") != 1 and not per_sequence:
            raise MixingRefused(f"{path.name}: entry is not recorded as group 1 (group_size={r.get('group_size')!r}) "
                                f"nor as per-sequence numerics")
        return r
