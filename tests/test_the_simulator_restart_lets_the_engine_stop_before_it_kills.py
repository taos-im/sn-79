"""The simulator restart lets the engine stop on its own before it kills it.

The restart ran 'pm2 delete simulator' under a 10 s timeout and then killed every engine process, so the engine died
about 11 s after the stop whatever the pm2 entry's kill timeout said. At a run end that cuts nothing (the run is over
and the engine idles after its last step), but on the unhealthy-engine path mid-run it cut the shutdown checkpoint the
engine writes at its next stop barrier: the resume then loaded an older checkpoint and the replayed stretch counted
twice. Now each engine is asked to stop (SIGINT, which it honours at its barrier) and waited for, past the 60 s kill
timeout the validator registers when the restart is mid-run and briefly at a run end; the pm2 entry is then removed
and only what is still running is killed. The exchange engine is left running."""
import inspect
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import taos.im.validator.update as upd  # noqa: E402


class _Proc:
    def __init__(self, pid, cmdline):
        self.pid = pid
        self.info = {"pid": pid, "name": "taosim", "cmdline": cmdline}
        self.signals = []
        self.killed = False

    def send_signal(self, sig):
        self.signals.append(sig)

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        return 0


def _host(monkeypatch, procs, exits):
    calls = []
    monkeypatch.setattr(upd.psutil, "process_iter", lambda attrs=None: iter(list(procs)))

    def wait_procs(ps, timeout=None, callback=None):
        calls.append(("wait", timeout))
        return [p for p in ps if p.pid in exits], [p for p in ps if p.pid not in exits]

    def run(cmd, **kwargs):
        calls.append(("run", tuple(cmd)))
        for p in procs:
            if p.pid in exits:
                procs.remove(p)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(upd.psutil, "wait_procs", wait_procs)
    monkeypatch.setattr(upd.subprocess, "run", run)
    monkeypatch.setattr(upd.time, "sleep", lambda s: None)
    return calls


def _engine(pid=11):
    return _Proc(pid, ["../build/src/cpp/taosim", "-c", "latest"])


def test_the_engine_is_asked_to_stop_and_waited_for_before_the_pm2_entry_goes(monkeypatch):
    sim = _engine()
    calls = _host(monkeypatch, [sim], exits={11})
    assert upd.stop_simulator(True, upd.STOP_WAIT_S) == (1, 0)
    assert sim.signals == [signal.SIGINT] and not sim.killed
    assert calls.index(("wait", upd.STOP_WAIT_S)) < calls.index(("run", ("pm2", "delete", "simulator")))


def test_an_engine_that_does_not_stop_in_time_is_killed(monkeypatch):
    sim = _engine()
    calls = _host(monkeypatch, [sim], exits=set())
    assert upd.stop_simulator(False, upd.STOP_WAIT_S) == (0, 1)
    assert sim.signals == [signal.SIGINT] and sim.killed
    assert not any(c[0] == "run" for c in calls), "no pm2 entry, so nothing to delete"


def test_the_exchange_engine_is_left_alone(monkeypatch):
    sim = _engine()
    xch = _Proc(22, ["../build/src/cpp/taosim", "-e", "config/exchange_0.xml"])
    _host(monkeypatch, [sim, xch], exits={11})
    upd.stop_simulator(False, upd.STOP_WAIT_S)
    assert xch.signals == [] and not xch.killed


def test_with_no_engine_running_nothing_waits(monkeypatch):
    calls = _host(monkeypatch, [], exits=set())
    assert upd.stop_simulator(True, upd.STOP_WAIT_S) == (0, 0)
    assert not any(c[0] == "wait" for c in calls)


def test_mid_run_the_wait_outlasts_the_registered_kill_timeout_and_a_run_end_waits_briefly():
    assert upd.stop_wait(end=False) == upd.STOP_WAIT_S >= 65
    assert upd.stop_wait(end=True) == upd.END_STOP_WAIT_S <= 15
    assert '"--kill-timeout", "60000"' in inspect.getsource(upd.restart_simulator)


def test_the_restart_stops_through_it():
    src = inspect.getsource(upd.restart_simulator)
    assert "stop_simulator('simulator' in pm2_processes, stop_wait(end))" in src
    assert "_kill_simulator_processes()" not in src
