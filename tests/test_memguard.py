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
