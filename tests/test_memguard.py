"""MemGuard trips on a swapout surge or sustained low free memory DURING a job (not only at start), stays quiet
otherwise. Synthetic probes; action='flag' so the test process is not signalled."""
import time

from exl3_mlx.memguard import PAGE, MemGuard


def _guard(seq, **kw):
    it = iter(seq)
    last = [None]

    def probe():
        try:
            last[0] = next(it)
        except StopIteration:
            pass
        return last[0]
    return MemGuard(period=0.01, action="flag", log=lambda m: None, probe=probe, **kw)


def _wait(g, t=1.0):
    g.start()
    end = time.time() + t
    while time.time() < end and g.tripped is None:
        time.sleep(0.01)
    g.stop()
    return g.tripped


def test_quiet_when_memory_is_fine():
    assert _wait(_guard([(1000, 60)] * 50), 0.3) is None


def test_trips_on_swapout_surge_midway():
    surge = 500 * 1024 * 1024 // PAGE
    seq = [(1000, 60)] * 10 + [(1000 + surge, 60)] * 10  # fine at start, surge later
    assert "swapouts" in (_wait(_guard(seq, max_swap_mb=400)) or "")


def test_trips_on_sustained_low_free():
    assert "free memory" in (_wait(_guard([(1000, 60)] * 5 + [(1000, 3)] * 500, min_free_pct=8, hold=0.05)) or "")


def test_brief_dip_does_not_trip():
    seq = [(1000, 60), (1000, 3), (1000, 60)] * 30
    assert _wait(_guard(seq, min_free_pct=8, hold=0.5), 0.3) is None


# ---- load grace (2026-10-31 19:53 vakarismb: idle host, ~450 MB swap burst while loading the pack, surge rule tripped)
SURGE = 500 * 1024 * 1024 // PAGE


def _graced(seq, **kw):
    return _guard(seq, max_swap_mb=400, swap_armed=False, **kw)


def test_load_time_burst_ignored_before_loaded():
    g = _graced([(1000, 60)] * 5 + [(1000 + SURGE, 60)] * 500, arm_cap_s=60)
    assert _wait(g, 0.4) is None and g.armed_by is None


def test_burst_before_loaded_does_not_count_after_arming():
    """The window restarts at arming: a burst during load, then loaded(), then flat -> quiet."""
    seq = [(1000, 60)] * 3 + [(1000 + SURGE, 60)] * 3000
    g = _graced(seq, arm_cap_s=60)
    g.start()
    time.sleep(0.15)  # the burst happens while unarmed
    g.loaded()
    time.sleep(0.3)
    g.stop()
    assert g.tripped is None and g.armed_by == "loaded"


def test_post_load_surge_trips():
    state = {"sw": 1000}
    g = MemGuard(period=0.01, action="flag", log=lambda m: None, probe=lambda: (state["sw"], 60), max_swap_mb=400,
                 swap_armed=False, arm_cap_s=60)
    g.start()
    state["sw"] += SURGE  # load-time burst: ignored
    time.sleep(0.1)
    g.loaded()
    time.sleep(0.1)
    assert g.tripped is None
    state["sw"] += SURGE  # a real surge after the model is resident
    end = time.time() + 1.0
    while time.time() < end and g.tripped is None:
        time.sleep(0.01)
    g.stop()
    assert "swapouts" in (g.tripped or "")


def test_low_free_during_load_trips():
    g = _graced([(1000, 60)] * 3 + [(1000, 3)] * 500, arm_cap_s=60, min_free_pct=8, hold=0.05)
    assert "free memory" in (_wait(g) or "") and g.armed_by is None  # unarmed surge rule, low-free still fired


def test_cap_arms_without_loaded_signal():
    state = {"sw": 1000}
    g = MemGuard(period=0.01, action="flag", log=lambda m: None, probe=lambda: (state["sw"], 60), max_swap_mb=400,
                 swap_armed=False, arm_cap_s=0.1)
    g.start()
    time.sleep(0.3)
    assert g.armed_by == "cap" and g.tripped is None
    state["sw"] += SURGE
    end = time.time() + 1.0
    while time.time() < end and g.tripped is None:
        time.sleep(0.01)
    g.stop()
    assert "swapouts" in (g.tripped or "")


def test_default_is_armed_from_start():
    """Existing callers (no swap_armed argument) keep the old behaviour."""
    assert MemGuard(action="flag", probe=lambda: (0, 60)).armed_by == "start"


def test_r0_reference_arms_on_loaded_signal():
    """r0_reference builds its guard unarmed with a 5 min cap and calls loaded() after the first row."""
    from pathlib import Path
    src = (Path(__file__).resolve().parent.parent / "tools" / "r0_reference.py").read_text()
    assert "swap_armed=False, arm_cap_s=300.0" in src and "guard.loaded()" in src
