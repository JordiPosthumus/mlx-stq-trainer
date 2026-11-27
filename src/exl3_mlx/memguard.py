"""Continuous memory guard for MLX jobs on shared Macs (2026-10-31: a start-only free-memory gate let a reference pass
overlap a prefix producer's next group on the 24 GB Vejas laptop and thrash swap). A daemon thread polls vm_stat
swapouts and memory_pressure's free % every `period` s for the WHOLE job; it trips when swapouts grow by more than
`max_swap_mb` within any `window` s, or free memory stays below `min_free_pct` for `hold` s. On a trip it logs why and
sends SIGTERM to its own process (with_gpu_lock's trap stops the group and releases the lock); work already written
(per-row files) survives.
Load grace (2026-10-31 19:53, vakarismb: an IDLE 24 GB M5 Pro swapped ~450 MB in 4 s while loading the pack, and the
surge rule killed a 3-row reference check before its first row): with swap_armed=False the swapout-surge rule is off
until the job calls loaded() (its explicit "model resident" signal) or arm_cap_s passes, whichever comes first; the
surge window starts fresh at that moment, so load-time swapouts never count. The low-free rule is ALWAYS on, load
included.
  from exl3_mlx.memguard import MemGuard; g = MemGuard(log=print).start(); ...; g.stop()
  g = MemGuard(swap_armed=False, arm_cap_s=300).start(); model = load(); g.loaded(); ..."""
from __future__ import annotations

import os
import signal
import subprocess
import threading
import time

PAGE = 16384


def _swapouts():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith("Swapouts"):
            return int(line.split(":")[1].strip().rstrip("."))
    return 0


def _free_pct():
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout.strip().splitlines()
    try:
        return int(out[-1].rsplit(" ", 1)[-1].rstrip("%"))
    except (IndexError, ValueError):
        return 100


class MemGuard:
    def __init__(self, *, max_swap_mb=400, window=30, min_free_pct=8, hold=10, period=2.0, log=print,
                 action="sigterm", probe=None, swap_armed=True, arm_cap_s=300.0):
        self.max_pages = max_swap_mb * 1024 * 1024 // PAGE
        self._armed = threading.Event()
        if swap_armed:
            self._armed.set()
        self.arm_cap_s = arm_cap_s
        self.armed_by = "start" if swap_armed else None
        self.window, self.min_free, self.hold, self.period = window, min_free_pct, hold, period
        self.log, self.action = log, action
        self.probe = probe or (lambda: (_swapouts(), _free_pct()))
        self.tripped = None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._t.start()
        return self

    def loaded(self):
        """The job's explicit 'model resident' signal: arm the swapout-surge rule now (window starts fresh)."""
        if not self._armed.is_set():
            self.armed_by = "loaded"
            self._armed.set()
            self.log("[memguard] swap-surge rule armed (loaded)")

    def stop(self):
        self._stop.set()
        self._t.join(timeout=5)

    def _trip(self, why):
        self.tripped = why
        self.log(f"[memguard] TRIP: {why}")
        if self.action == "sigterm":
            os.kill(os.getpid(), signal.SIGTERM)

    def _run(self):
        hist, low_since, t0 = [], None, time.monotonic()
        while not self._stop.is_set():
            sw, free = self.probe()
            now = time.monotonic()
            if not self._armed.is_set() and now - t0 >= self.arm_cap_s:
                self.armed_by = "cap"
                self._armed.set()
                self.log(f"[memguard] swap-surge rule armed (cap {self.arm_cap_s:.0f}s, no loaded() signal)")
            armed = self._armed.is_set()
            if armed:  # swapouts are only recorded once armed, so the surge window starts at arming
                hist.append((now, sw))
                hist = [(t, s) for t, s in hist if now - t <= self.window]
            if armed and sw - hist[0][1] > self.max_pages:
                return self._trip(f"swapouts +{sw - hist[0][1]} pages in {now - hist[0][0]:.0f}s "
                                  f"(> {self.max_pages} pages)")
            if free < self.min_free:
                low_since = low_since or now
                if now - low_since >= self.hold:
                    return self._trip(f"free memory {free}% < {self.min_free}% for {now - low_since:.0f}s")
            else:
                low_since = None
            self._stop.wait(self.period)
