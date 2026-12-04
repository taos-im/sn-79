# SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""
Validator self-update helpers: git repo checking, Python package reinstall,
C++ simulator rebuild, and simulator process lifecycle management.
"""
import time
import traceback
import json

# Bittensor
import bittensor as bt

from typing import Tuple

import os
import signal
import subprocess
import psutil

from taos.common.utils.misc import run_process
from taos.im.validator import signed_release
from taos.im.neurons.validator import Validator
        
def classify_changes(self, old_commit, new_commit) -> Tuple[bool, bool, bool, bool]:
    """
    Sort the files that differ between two commits into the four classes the updater acts on.

    old(local) → new(incoming): b_path is the incoming file path, a_path the fallback for deletions.
    Used for local→remote (what a pull would bring) and for start→HEAD (what a pull by hand already
    brought under a running process).

    Returns:
        Tuple[bool, bool, bool, bool]: (validator_py_changed, simulator_config_changed,
            simulator_py_changed, simulator_cpp_changed).
    """
    validator_py = simulator_config = simulator_py = simulator_cpp = False
    diff = old_commit.diff(new_commit)
    for cht in diff.change_type:
        for c in diff.iter_change_type(cht):
            path = c.b_path or c.a_path
            if not path:
                continue
            # getattr: this can run at startup before the engine init has set simulator_config_file.
            if str(self.repo_path / path) == getattr(self, 'simulator_config_file', None):
                simulator_config = True
            if path.endswith('.cpp'):
                simulator_cpp = True
            if path.endswith('.py'):
                if 'simulate/trading' in path:
                    simulator_py = True
                else:
                    validator_py = True
    return validator_py, simulator_config, simulator_py, simulator_cpp


def _process_chain():
    """This process and its ancestors, nearest first (psutil objects); patched in tests."""
    chain = []
    try:
        proc = psutil.Process(os.getpid())
        while proc is not None:
            chain.append(proc)
            proc = proc.parent()
    except psutil.Error:
        pass
    return chain


def pm2_self_entry():
    """
    The pm2 entry supervising THIS process, or None.

    pm2 runs `bash -c "<VALIDATOR_CMD>"`, so the entry's pid is an ancestor of the Python process rather
    than the process itself; match any ancestor's pid against `pm2 jlist`. Resolving the entry from the
    process tree, rather than assuming it is named "validator", is what lets a restart keep the name and
    the full command line run_validator.sh registered (validator-sim-<network> with every flag).
    """
    try:
        r = subprocess.run(['pm2', 'jlist'], capture_output=True, text=True, timeout=10.0)
        entries = json.loads(r.stdout) if r.stdout else []
    except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError):
        return None
    by_pid = {}
    for e in entries:
        try:
            by_pid[int(e.get('pid'))] = e
        except (TypeError, ValueError):
            continue
    for proc in _process_chain():
        if proc.pid in by_pid:
            return by_pid[proc.pid]
    return None


def check_repo(self : Validator) -> Tuple[bool, bool, bool, bool]:
    """
    Check the git repository for updates with timeout protection.

    Args:
        self (Validator): The intelligent markets simulation validator.

    Returns:
        Tuple[bool, bool, bool, bool]: (validator_py_changed, simulator_config_changed,
            simulator_py_changed, simulator_cpp_changed). All False on error.
    """
    check_timeout = 30.0
    try:
        bt.logging.info("Checking repo for updates...")
        start_time = time.time()
        remote = self.repo.remotes[self.config.repo.remote]
        branch = self.repo.active_branch.name
        mode = auto_update_mode(self)
        self._release_plan = None
        if mode == "off":
            bt.logging.info("Auto-update is off (--repo.auto_update off): not checking for updates")
            return False, False, False, False
        if mode == "signed":
            plan = signed_release.plan_update(self.repo_path, remote.name, branch)
            self._release_plan = plan
            if plan["action"] == "refuse":
                bt.logging.error(f"NOT UPDATING: {plan['reason']}")
                self.pagerduty_alert(f"Release not applied: {plan['reason']}",
                                     dedup_key=f"unverified-release-{plan.get('tag')}")
                return False, False, False, False
            if plan["action"] != "update":
                bt.logging.info(f"Nothing to update: {plan['reason']}")
                return False, False, False, False
            local_commit = self.repo.head.commit
            target = self.repo.commit(plan["commit"])
            bt.logging.info(f"Verified release {plan['tag']} ({target.hexsha[:8]}) is ahead of {local_commit.hexsha[:8]}")
            return classify_changes(self, local_commit, target)
        fetch_start = time.time()
        try:
            remote.fetch(branch)
        except Exception as fetch_exc:
            # The active branch may not exist on the remote (e.g. a local-only
            # dev/deploy branch). Nothing to update against — skip quietly
            # rather than error + PD-alert every cycle.
            bt.logging.info(
                f"Skipping update check — cannot fetch '{branch}' from remote: {fetch_exc}"
            )
            return False, False, False, False
        fetch_time = time.time() - fetch_start
        if fetch_time > 10.0:
            bt.logging.warning(f"Git fetch took {fetch_time:.1f}s (slow network?)")
        local_commit = self.repo.head.commit
        try:
            remote_commit = remote.refs[branch].commit
        except (IndexError, KeyError):
            bt.logging.info(f"Skipping update check — no remote ref for '{branch}'")
            return False, False, False, False
        validator_py_files_changed = False
        simulator_config_changed = False
        simulator_py_files_changed = False
        simulator_cpp_files_changed = False
        # Only auto-update when the remote is STRICTLY AHEAD of local — i.e. local
        # is an ancestor of remote (a clean fast-forward of incoming commits). If
        # local == remote we're current; if local is AHEAD (outgoing, unpushed
        # commits) or the histories have DIVERGED, do NOT pull/rebuild. Treating
        # our own outgoing commits as "changes to pull" was the spurious-update
        # bug: check_repo diffed remote↔local, saw the local-only commits, and
        # triggered a pointless pull + rebuild/restart every cycle.
        if local_commit != remote_commit and not self.repo.is_ancestor(local_commit, remote_commit):
            bt.logging.info(
                f"Local '{branch}' is ahead of / diverged from remote "
                f"({local_commit.hexsha[:8]} vs {remote_commit.hexsha[:8]}) — not auto-updating."
            )
        elif local_commit != remote_commit:
            diff_start = time.time()
            (validator_py_files_changed, simulator_config_changed,
             simulator_py_files_changed, simulator_cpp_files_changed) = classify_changes(self, local_commit, remote_commit)
            diff_time = time.time() - diff_start
            bt.logging.debug(f"Git diff processed in {diff_time:.1f}s")
        total_time = time.time() - start_time
        if total_time > check_timeout:
            bt.logging.warning(f"Repo check took {total_time:.1f}s (timeout threshold: {check_timeout}s)")
        if not any([validator_py_files_changed, simulator_config_changed, 
                   simulator_py_files_changed, simulator_cpp_files_changed]):
            bt.logging.info(f"Nothing to update (checked in {total_time:.1f}s)")
        else:
            bt.logging.info(
                f"Changes to pull (checked in {total_time:.1f}s): "
                f"[{validator_py_files_changed=}, {simulator_config_changed=}, "
                f"{simulator_py_files_changed=}, {simulator_cpp_files_changed=}]"
            )
        return (validator_py_files_changed, simulator_config_changed, 
                simulator_py_files_changed, simulator_cpp_files_changed)
    except Exception as ex:
        bt.logging.error(f"Failed to check repo: {ex}")
        bt.logging.error(traceback.format_exc())
        self.pagerduty_alert(
            f"Failed to check repo: {ex}", 
            details={"traceback": traceback.format_exc()}
        )
        return False, False, False, False

def auto_update_mode(self) -> str:
    """The configured self-update mode (signed, branch or off); branch when unset or unknown."""
    mode = str(getattr(getattr(self.config, "repo", None), "auto_update", None) or "branch")
    return mode if mode in signed_release.MODES else "branch"


def pull_release(self, remote) -> None:
    """Move the tree to what check_repo found: the verified release tag in the signed mode, the branch tip in
    the branch mode, nothing when off or when there is nothing verified to apply."""
    mode = auto_update_mode(self)
    if mode == "off":
        return
    if mode == "signed":
        plan = getattr(self, "_release_plan", None) or {}
        if plan.get("action") == "update":
            signed_release.apply_update(self.repo_path, plan["tag"])
            bt.logging.success(f"UPDATED TO VERIFIED RELEASE {plan['tag']}")
        return
    remote.pull()


def update_validator(self : Validator, restart: bool = True) -> None:
    """
    Reinstall the package and restart the validator process, or leave the restart to the run that is about to open.

    With restart=False (the run-end path) the code is installed and the restart is owed to the engine handler,
    which takes it once the new run's start event has been handled and the state saved on the new clock. A restart
    taken within seconds of starting the new engine replaced the process while it was handling that event, and the
    replacement loaded the state saved before it, with the old run's last window still on the old clock.

    Attempts a PM2-managed restart first; falls back to killing the Python process
    directly if PM2 is not available.

    Args:
        self (Validator): The intelligent markets simulation validator.

    Raises:
        subprocess.TimeoutExpired: If the restart command exceeds 30 s.
        Exception: On any other pip install or process-management failure.
    """
    try:
        py_cmd = ["pip", "install", "-e", "."]
        if (self.repo_path / "constraints.txt").exists():
            py_cmd += ["-c", "constraints.txt"]
        bt.logging.info("UPDATING VALIDATOR (PY)...")
        
        update_start = time.time()
        make = run_process(py_cmd, cwd=(self.repo_path).resolve())
        update_time = time.time() - update_start
        
        if make.returncode == 0:
            bt.logging.success(f"VALIDATOR PY UPDATE SUCCESSFUL ({update_time:.1f}s).")
        else:
            raise Exception(f"FAILED TO COMPLETE VALIDATOR PY UPDATE:\n{make.stderr}")
        if not restart:
            self._restart_when_run_opens = time.time()
            bt.logging.warning(
                "VALIDATOR PY UPDATED; the restart waits until the new run has opened and its state is saved on the "
                "new clock (engines/simulation.py takes it after the start event)"
            )
            return
        restart_validator_process(self)
        return

    except subprocess.TimeoutExpired:
        bt.logging.error("Validator restart command timed out after 30s")
        self.pagerduty_alert("Validator restart timeout")
        raise
    except Exception as ex:
        bt.logging.error(f"Failed to update validator: {ex}")
        bt.logging.error(traceback.format_exc())
        self.pagerduty_alert(
            f"Failed to update validator: {ex}",
            details={"traceback": traceback.format_exc()}
        )
        raise


def restart_validator_process(self : Validator) -> None:
    """
    Restart this validator through the pm2 entry that supervises it.

    Args:
        self (Validator): The intelligent markets simulation validator.

    Raises:
        subprocess.TimeoutExpired: If the restart command exceeds 30 s.
        Exception: On any other process-management failure.
    """
    try:
        try:
            pm2_result = subprocess.run(
                ['pm2', 'jlist'], 
                capture_output=True, 
                text=True, 
                timeout=10.0
            )
            pm2_json = pm2_result.stdout
            pm2_js = json.loads(pm2_json) if pm2_json else []
        except subprocess.TimeoutExpired:
            bt.logging.warning("PM2 jlist timed out after 10s")
            pm2_js = []
        except json.JSONDecodeError as e:
            bt.logging.warning(f"Failed to parse PM2 JSON: {e}")
            pm2_js = []
        
        # Restart the entry that supervises THIS process, by pm_id, so the name and the full command line
        # run_validator.sh registered (validator-sim-<network>, --port, --prometheus.port, --neuron.timeout,
        # the engine and gentrx flags) survive the restart. The old fallback re-registered the validator as
        # "validator" with five flags, which on a deployed host moves the metrics port and drops the engine
        # arguments: a misconfigured validator that looks alive. Better to stay on the old code and page.
        restart_cmd = None
        entry = pm2_self_entry()
        if entry is not None:
            bt.logging.info(f"FOUND OUR pm2 ENTRY: {entry.get('name')} (pm_id {entry.get('pm_id')}).")
            restart_cmd = ["pm2", "restart", str(entry.get('pm_id'))]
        elif len(pm2_js) > 0 and 'validator' in {p['name']: p for p in pm2_js}:
            bt.logging.info("FOUND VALIDATOR IN pm2 PROCESSES.")
            restart_cmd = ["pm2", "restart", "validator"]
        if not restart_cmd:
            bt.logging.error("No pm2 entry supervises this validator; not restarting with a truncated command line.")
            self.pagerduty_alert(
                "Validator code updated but not restarted: no pm2 entry resolves to this process, so an "
                "automatic restart would drop the registered flags. Restart it by hand with its full command line."
            )
            return
        bt.logging.info(f"RESTARTING VALIDATOR: {' '.join(restart_cmd)}")
        validator = subprocess.run(
            restart_cmd, 
            cwd=str((self.repo_path / 'taos' / 'im' / 'neurons').resolve()), 
            shell=isinstance(restart_cmd, str),
            capture_output=True,
            timeout=30.0
        )
        
        if validator.returncode != 0:
            bt.logging.warning(
                f"Validator restart returned code {validator.returncode}\n"
                f"STDOUT: {validator.stdout}\nSTDERR: {validator.stderr}"
            )
        
        return
        
    except subprocess.TimeoutExpired:
        bt.logging.error("Validator restart command timed out after 30s")
        self.pagerduty_alert("Validator restart timeout")
        raise
    except Exception as ex:
        bt.logging.error(f"Failed to update validator: {ex}")
        bt.logging.error(traceback.format_exc())
        self.pagerduty_alert(
            f"Failed to update validator: {ex}",
            details={"traceback": traceback.format_exc()}
        )
        raise

def rebuild_simulator(self : Validator) -> None:
    """
    Recompile the C++ simulator and reinstall its Python bindings.

    Runs cmake + cmake --build using g++-14, then reinstalls the Python
    package from simulate/trading.

    Args:
        self (Validator): The intelligent markets simulation validator.

    Raises:
        subprocess.TimeoutExpired: If any subprocess exceeds its timeout.
        Exception: On cmake, build, or pip install failures.
    """
    try:
        gcc_version_proc = subprocess.run(
            ['g++', '-dumpversion'], 
            capture_output=True, 
            timeout=5.0
        )
        
        if gcc_version_proc.returncode == 0:
            gcc_version = gcc_version_proc.stdout.decode().strip()
            gcc14_check_proc = subprocess.run(
                ['g++-14', '-dumpversion'], 
                capture_output=True, 
                timeout=5.0
            )
            if gcc14_check_proc.returncode != 0:
                raise Exception(
                    f"Could not find g++-14 on system: "
                    f"{gcc14_check_proc.stderr.decode()}"
                )
        else:
            raise Exception(
                f"Could not find g++ version: "
                f"{gcc_version_proc.stderr.decode()}"
            )
        
        if gcc_version != '14':
            make_cmd = [
                "cmake", "-DENABLE_TRACES=1", "-DCMAKE_BUILD_TYPE=Release", 
                "..", "-D", "CMAKE_CXX_COMPILER=g++-14"
            ]
        else:
            make_cmd = [
                "cmake", "-DENABLE_TRACES=1", "-DCMAKE_BUILD_TYPE=Release", ".."
            ]

        bt.logging.info("REBUILDING SIMULATOR (MAKE)...")
        make_start = time.time()
        make = run_process(
            make_cmd, 
            (self.repo_path / 'simulate' / 'trading' / 'build').resolve()
        )
        make_time = time.time() - make_start
        
        if make.returncode == 0:
            bt.logging.success(f"MAKE PROCESS SUCCESSFUL ({make_time:.1f}s). BUILDING...")
            
            build_cmd = ["cmake", "--build", "."]
            bt.logging.info("REBUILDING SIMULATOR (BUILD)...")
            build_start = time.time()
            build = run_process(
                build_cmd, 
                cwd=(self.repo_path / 'simulate' / 'trading' / 'build').resolve()
            )
            build_time = time.time() - build_start
            
            if build.returncode == 0:
                bt.logging.success(f"REBUILT SIMULATOR ({build_time:.1f}s).")
            else:
                raise Exception(
                    f"FAILED TO COMPLETE SIMULATOR BUILD:\n{build.stderr}"
                )
        else:
            raise Exception(f"FAILED TO COMPLETE SIMULATOR MAKE:\n{make.stderr}")

        py_cmd = ["pip", "install", "-e", "."]
        if (self.repo_path / "constraints.txt").exists():
            py_cmd += ["-c", str((self.repo_path / "constraints.txt").resolve())]
        bt.logging.info("REBUILDING SIMULATOR (PY)...")
        py_start = time.time()
        py = run_process(
            py_cmd, 
            cwd=(self.repo_path / 'simulate' / 'trading').resolve()
        )
        py_time = time.time() - py_start
        
        if py.returncode == 0:
            bt.logging.success(f"PY UPDATE SUCCESSFUL ({py_time:.1f}s).")
        else:
            raise Exception(
                f"FAILED TO COMPLETE SIMULATOR PY UPDATE:\n{py.stderr}"
            )
            
    except subprocess.TimeoutExpired as e:
        bt.logging.error(f"Simulator rebuild timeout: {e}")
        self.pagerduty_alert(f"Simulator rebuild timeout: {e}")
        raise
    except Exception as ex:
        bt.logging.error(f"Failed to rebuild simulator: {ex}")
        bt.logging.error(traceback.format_exc())
        self.pagerduty_alert(
            f"Failed to rebuild simulator: {ex}",
            details={"traceback": traceback.format_exc()}
        )
        raise

def _is_simulator_cmdline(cmdline: str) -> bool:
    """A simulation engine's command line, and never the exchange engine's.

    Both run ../build/src/cpp/taosim; the exchange is started with -e. Matching the binary alone would kill the
    exchange at every simulation run end on a host running both mechanisms.
    """
    if '../build/src/cpp/taosim' not in cmdline:
        return False
    return '-e' not in cmdline.split()


def _kill_simulator_processes() -> int:
    """Kill every simulation engine process; the exchange engine is left running. Returns how many."""
    killed_count = 0
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            cmdline = ' '.join(proc.info['cmdline'] or [])
            if _is_simulator_cmdline(cmdline):
                bt.logging.info(
                    f"FOUND SIMULATOR PROCESS `{proc.info['name']}` "
                    f"WITH PID {proc.info['pid']}"
                )
                proc.kill()
                proc.wait(timeout=5.0)
                killed_count += 1
        except (psutil.NoSuchProcess, psutil.TimeoutExpired) as e:
            bt.logging.warning(f"Error killing simulator process: {e}")
    return killed_count


# The longest a restart mid-run waits for the engine to stop on its own: past the 60 s kill timeout the validator
# registers, so an engine reaching its stop barrier writes its shutdown checkpoint before anything is killed. At a run
# end the run is over and the engine idles after its last step without reaching a barrier, so the wait there is short.
STOP_WAIT_S = 65.0
END_STOP_WAIT_S = 10.0


def stop_wait(end: bool) -> float:
    """How long a restart waits for the engine to stop on its own: briefly at a run end, past the kill timeout
    mid-run."""
    return END_STOP_WAIT_S if end else STOP_WAIT_S


def stop_simulator(in_pm2: bool, wait_s: float) -> tuple[int, int]:
    """Stop every simulation engine: ask each to stop (SIGINT, which the engine honours at its next barrier, writing its
    shutdown checkpoint), wait up to wait_s for them to exit, remove the pm2 entry, then kill only what is still
    running. The exchange engine is left running. Returns (stopped on their own, killed)."""
    asked = []
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            if _is_simulator_cmdline(' '.join(proc.info['cmdline'] or [])):
                bt.logging.info(f"ASKING SIMULATOR PROCESS `{proc.info['name']}` WITH PID {proc.info['pid']} TO STOP")
                proc.send_signal(signal.SIGINT)
                asked.append(proc)
        except psutil.NoSuchProcess:
            pass
    gone, alive = psutil.wait_procs(asked, timeout=wait_s) if asked else ([], [])
    if in_pm2:
        try:
            subprocess.run(['pm2', 'delete', 'simulator'], capture_output=True, timeout=10.0)
            time.sleep(1.0)
        except subprocess.TimeoutExpired:
            bt.logging.warning("PM2 delete timed out after 10s")
    killed = 0
    for proc in alive:
        try:
            proc.kill()
            proc.wait(timeout=5.0)
            killed += 1
        except (psutil.NoSuchProcess, psutil.TimeoutExpired) as e:
            bt.logging.warning(f"Error killing simulator process: {e}")
    return len(gone), killed


def restart_simulator(self : Validator, end : bool = False) -> None:
    """
    Stop the running simulator and start a new one, optionally resuming from checkpoint.

    Kills any existing PM2 or bare simulator process, then attempts to resume
    from the latest checkpoint unless `end` is True or the checkpoint fails health
    check, in which case a fresh simulation is started from the config file.

    In exchange mode this is a no-op — the external LOB engine must be restarted
    manually.

    Args:
        self (Validator): The intelligent markets simulation validator.
        end (bool): If True, skip checkpoint resume and start a new simulation.
            Defaults to False.

    Raises:
        subprocess.TimeoutExpired: If any subprocess exceeds its timeout.
        Exception: On any process-management failure.
    """
    if getattr(getattr(self, 'engine', None), 'mode', 'simulation') == 'exchange':
        bt.logging.warning(
            "Exchange mode: cannot auto-restart the LOB exchange engine — "
            "manual restart required"
        )
        return
    try:
        try:
            pm2_result = subprocess.run(
                ['pm2', 'jlist'], 
                capture_output=True, 
                text=True, 
                timeout=10.0
            )
            pm2_json = pm2_result.stdout
            pm2_js = json.loads(pm2_json) if pm2_json else []
        except subprocess.TimeoutExpired:
            bt.logging.warning("PM2 jlist timed out after 10s")
            pm2_js = []
        except json.JSONDecodeError as e:
            bt.logging.warning(f"Failed to parse PM2 JSON: {e}")
            pm2_js = []
        pm2_processes = {p['name']: p for p in pm2_js}
        if 'simulator' in pm2_processes:
            bt.logging.info("STOPPING EXISTING SIMULATOR IN PM2...")
        # THE ENGINE STOPS BEFORE IT IS KILLED. A delete under a 10 s timeout followed by a kill ended the engine 11 s
        # after the stop, before a mid-run engine reached its barrier and wrote its shutdown checkpoint.
        stopped, killed_count = stop_simulator('simulator' in pm2_processes, stop_wait(end))
        if stopped:
            bt.logging.info(f"{stopped} simulator process(es) stopped on their own")
        if killed_count > 0:
            bt.logging.info(f"Killed {killed_count} simulator process(es)")
            time.sleep(2.0)

        # If the latest checkpoint sits at or past the configured sim duration, a
        # `-c latest` resume loads EOF state and the sim exits immediately on its
        # next tick — leaving the monitor in a restart loop. Detect that case here
        # and force a fresh start instead. Checkpoint dirs are named
        # `<sim_time_ns>.ckptd` and the duration is the XML `Simulation duration=`
        # attribute (ns).
        if not end:
            try:
                from pathlib import Path
                import re
                logs_root = (self.repo_path / 'simulate' / 'trading' / 'run' / 'logs').resolve()
                run_dirs = sorted(
                    (d for d in logs_root.iterdir() if d.is_dir() and (d / 'ckpt').is_dir()),
                    key=lambda d: d.stat().st_mtime,
                )
                if run_dirs:
                    ckpt_dir = run_dirs[-1] / 'ckpt'
                    ckpts = sorted(
                        d for d in ckpt_dir.iterdir()
                        if d.is_dir() and d.name.endswith('.ckptd')
                    )
                    if ckpts:
                        latest_ckpt_ns = int(ckpts[-1].name.split('.')[0])
                        cfg_path = getattr(self, 'simulator_config_file', None)
                        duration_ns = None
                        if cfg_path and Path(cfg_path).is_file():
                            with open(cfg_path) as _cf:
                                m = re.search(r'\bduration\s*=\s*"(\d+)"', _cf.read())
                                if m:
                                    duration_ns = int(m.group(1))
                        if duration_ns and latest_ckpt_ns >= duration_ns:
                            bt.logging.warning(
                                f"Latest checkpoint at {latest_ckpt_ns}ns is at/past sim "
                                f"duration {duration_ns}ns ({ckpts[-1].name}) — forcing fresh "
                                f"sim to break the EOF restart loop"
                            )
                            end = True
            except Exception as _eof_ex:
                bt.logging.debug(f"EOF-checkpoint pre-check failed (will attempt resume anyway): {_eof_ex}")

        if not end:
            # THROUGH THE WRAPPER, AND WITH THE KILL TIMEOUT, because pm2 re-runs whatever is
            # registered here verbatim for the rest of the box's life.
            #
            # A bare `taosim -c latest` replaces the entry the launcher installed, and takes two
            # things with it. The one-shot cold-start marker is read by start_simulator.sh, so
            # nothing that asks for a new simulation can be honoured once this has run -- the
            # request is silently a resume. And pm2 SIGKILLs 1600ms after the signal by default,
            # well before the engine reaches a barrier and writes its shutdown checkpoint, so every
            # intended stop becomes a crash and leaves nothing clean to resume from.
            #
            # start_simulator.sh resumes when there is a checkpoint and opens a new simulation when
            # there is not, which is the decision this line was trying to express in the first place.
            # ONLY WHERE THE WRAPPER EXISTS. A host that has the engine binary and no wrapper falls
            # back to the binary: registering the wrapper unconditionally would make every restart
            # there run a script that is not there, and the engine would never come back.
            #
            # The wrapper is given the layout this validator runs. The launcher sets SIMULATION_CONFIG
            # for itself, so under pm2 it may be absent; the validator's own simulator_config_file is
            # then the authority. A layout name that does not ship would make the wrapper refuse to
            # resume and start the engine on a missing file.
            _run_dir = (self.repo_path / 'simulate' / 'trading' / 'run')
            if (_run_dir / 'start_simulator.sh').exists():
                from pathlib import Path as _Path
                _sim_cfg = (os.environ.get('SIMULATION_CONFIG')
                            or _Path(getattr(self, 'simulator_config_file', None) or 'multiasset_simulation_0').stem)
                resume_cmd = [
                    "pm2", "start", "--no-autorestart", "--kill-timeout", "60000", "--name=simulator",
                    f"bash start_simulator.sh {_sim_cfg}"
                ]
            else:
                resume_cmd = [
                    "pm2", "start", "--no-autorestart", "--kill-timeout", "60000", "--name=simulator",
                    "../build/src/cpp/taosim -c latest"
                ]

            # STAMP THE RESTART BEFORE ATTEMPTING IT, so the health check two lines below judges this
            # engine by its own age rather than by a start_time belonging to the previous episode.
            #
            # `check_simulator` is called after a 2s sleep to decide whether the resume worked, and no
            # engine has delivered a state update 2s in. Its "no state yet" grace is anchored on
            # self.start_time, which is refreshed only when a state EVENT arrives carrying a new
            # episode -- so at this moment it still holds the OLD episode's start, the grace reads as
            # long expired, the resume is judged unhealthy, and control falls through to
            # "Falling back to new simulation" -- a COLD START that discards the episode the resume
            # had just correctly restored, losing the accumulated state and the run's continuity.
            self._sim_restart_at = time.time()

            bt.logging.info(f"ATTEMPTING TO RESUME SIMULATOR FROM CHECKPOINT: {' '.join(resume_cmd)}")
            resume_result = subprocess.run(
                resume_cmd, 
                cwd=str((self.repo_path / 'simulate' / 'trading' / 'run').resolve()), 
                shell=isinstance(resume_cmd, str),
                capture_output=True,
                timeout=30.0
            )

            checkpoint_success = False
            if resume_result.returncode == 0:
                time.sleep(2.0)
                if check_simulator(self):
                    bt.logging.success("SIMULATOR RESUMED FROM CHECKPOINT SUCCESSFULLY.")
                    checkpoint_success = True
                else:
                    bt.logging.warning("Checkpoint resume started but simulator not healthy. Falling back to new simulation.")
                    try:
                        subprocess.run(['pm2', 'delete', 'simulator'], capture_output=True, timeout=10.0)
                        time.sleep(1.0)
                    except Exception:
                        pass
            else:
                bt.logging.warning(
                    f"Failed to resume from checkpoint (returncode={resume_result.returncode}). "
                    f"Falling back to new simulation.\n"
                    f"STDERR: {resume_result.stderr.decode() if resume_result.stderr else 'N/A'}"
                )
        if end or not checkpoint_success:
            fallback_cmd = [
                "pm2", "start", "--no-autorestart", "--kill-timeout", "60000", "--name=simulator",
                f"../build/src/cpp/taosim -f {self.simulator_config_file}"
            ]
            bt.logging.info(f"STARTING NEW SIMULATION: {' '.join(fallback_cmd)}")
            simulator = subprocess.run(
                fallback_cmd, 
                cwd=str((self.repo_path / 'simulate' / 'trading' / 'run').resolve()), 
                shell=isinstance(fallback_cmd, str),
                capture_output=True,
                timeout=30.0
            )
            
            if simulator.returncode == 0:
                time.sleep(2.0)
                if check_simulator(self):
                    bt.logging.success("NEW SIMULATION STARTED SUCCESSFULLY.")
                else:
                    self.pagerduty_alert(
                        "FAILED TO START SIMULATOR! NOT FOUND IN PM2 AFTER RESTART."
                    )
            else:
                raise Exception(
                    f"FAILED TO START NEW SIMULATION:\n"
                    f"STDOUT: {simulator.stdout}\n"
                    f"STDERR: {simulator.stderr}"
                )
            
    except subprocess.TimeoutExpired:
        bt.logging.error("Simulator restart command timed out after 30s")
        self.pagerduty_alert("Simulator restart timeout")
        raise
    except Exception as ex:
        bt.logging.error(f"Failed to restart simulator: {ex}")
        bt.logging.error(traceback.format_exc())
        self.pagerduty_alert(
            f"Failed to restart simulator: {ex}",
            details={"traceback": traceback.format_exc()}
        )
        raise

def _page_silent_engine(self: Validator, name: str, status: str) -> None:
    """Page for an engine whose process is up but which has sent no state for longer than the check allows.

    The caller's verdict stays healthy, so nothing restarts it: a slow validator leaves the engine waiting in the
    same silence, and resuming a hung engine replays the hang. Keyed on the last state's time, so every check of
    one silence updates one incident.
    """
    age = time.time() - self.last_state_time
    self.pagerduty_alert(
        f"{name} process is {status} but no state has arrived for {age:.0f}s",
        method="check_simulator",
        dedup_key=f"{name.lower()}-silent:{int(self.last_state_time)}",
        details={"last_state_age_s": round(age), "status": status},
    )


def check_exchange(self: Validator) -> bool:
    """
    Check whether the exchange (LOB) / simulator process is alive and healthy.

    Returns True immediately if `last_state_time` indicates a recent heartbeat.
    Otherwise queries PM2 for a process named 'exchange', then falls back to
    scanning the process table for the taosim binary invoked with the -e flag.

    Args:
        self (Validator): The intelligent markets simulation validator.

    Returns:
        bool: True if the exchange/simulator process is alive, False otherwise.
    """
    try:
        # "NEVER SEEN A STATE" IS NOT HEALTHY ONCE THE GRACE HAS PASSED.
        #
        # engines/simulation.py sets `v.last_state_time = None` on every engine restart or
        # reconnect, so `not self.last_state_time` is the NORMAL state immediately after a restart --
        # and returning True for it unconditionally means the one condition this monitor exists to
        # catch is the one it can never see: the validator goes on logging "Simulator online!" every
        # 300s while issuing zero query rounds, and only a manual restart recovers it.
        #
        # Grace is measured from start_time, which simulation.py refreshes in the same handler that
        # clears last_state_time, so it means "since this episode began" rather than "since the
        # process started".
        if not self.last_state_time:
            # ANCHOR THE GRACE ON WHICHEVER HAPPENED LATER: the episode start, or the last time we
            # restarted the engine ourselves. start_time alone is wrong immediately after a restart --
            # it is refreshed only when a state EVENT arrives with a new episode, so a freshly resumed
            # engine is judged against the PREVIOUS episode's clock, reads as long past its grace, and
            # is declared unhealthy seconds after a perfectly good resume. restart_simulator then
            # treats that verdict as "the resume failed" and cold-starts instead.
            _ref = max(getattr(self, "start_time", None) or 0,
                       getattr(self, "_sim_restart_at", None) or 0)
            # 300s, matching the recency rule below. A literal rather than an env read: `os` is not
            # imported in this module, and a NameError here would fire inside the health check itself.
            return (time.time() - _ref) < 300
        if self.last_state_time >= time.time() - 300:
            return True
        try:
            pm2_result = subprocess.run(
                ['pm2', 'jlist'],
                capture_output=True,
                text=True,
                timeout=10.0,
            )
            pm2_js = json.loads(pm2_result.stdout) if pm2_result.stdout else []
        except subprocess.TimeoutExpired:
            bt.logging.error("PM2 jlist timed out after 10s during exchange health check")
            pm2_js = []
        except json.JSONDecodeError as e:
            bt.logging.error(f"Failed to parse PM2 JSON during exchange health check: {e}")
            pm2_js = []

        pm2_processes = {p['name']: p for p in pm2_js}
        if 'exchange' in pm2_processes:
            status = pm2_processes['exchange']['pm2_env']['status']
            if status != 'online':
                self.pagerduty_alert(f"Exchange process (PM2) has stopped! Status={status}")
                return False
            _page_silent_engine(self, "Exchange", status)
            return True

        # Fall back to raw process scan: taosim with -e flag
        try:
            for proc in psutil.process_iter(['cmdline']):
                args = proc.info['cmdline'] or []
                if any('taosim' in a for a in args) and '-e' in args:
                    _page_silent_engine(self, "Exchange", "running")
                    return True
        except Exception as e:
            bt.logging.error(f"Error checking exchange processes: {e}")
            return False

        self.pagerduty_alert("Exchange (LOB) process has stopped — manual restart required")
        return False
    except Exception as ex:
        bt.logging.error(f"Error during exchange health check: {ex}")
        bt.logging.error(traceback.format_exc())
        return False


# Remembered between calls so growth is measured across them, keyed by episode directory so a new
# episode measures itself rather than inheriting the previous one's size.
_ENGINE_PROGRESS: dict = {}


def _engine_log_is_growing(self) -> bool:
    """Is the engine still writing its episode log? Asked while it is too early to expect state.

    Conservative on every uncertainty: an unreadable directory reads as healthy. A false unhealthy
    kills a good engine and costs the whole episode; a false healthy only defers a restart by one
    check interval.
    """
    try:
        # A DEAD ENGINE IS UNHEALTHY AT ONCE, whatever its log looks like. Growth is the right
        # question ONLY for a process that is still there: a crashed or stopped engine writes
        # nothing, and waiting a whole check interval to notice would slow the production recovery
        # this monitor exists to perform. So absence is decided first, and only then progress.
        if not any(p.info["name"] == "taosim" for p in psutil.process_iter(["name"])):
            return False
        _dir = getattr(getattr(self, "simulation", None), "logDir", None)
        if not _dir:
            return True
        _size = 0
        for _entry in os.scandir(_dir):
            try:
                if _entry.is_file():
                    _size += _entry.stat().st_size
            except OSError:
                pass
        _prev_dir = _ENGINE_PROGRESS.get("dir")
        _prev_size = _ENGINE_PROGRESS.get("size")
        _ENGINE_PROGRESS["dir"], _ENGINE_PROGRESS["size"] = _dir, _size
        if _prev_dir != _dir or _prev_size is None:
            return True
        return _size > _prev_size
    except Exception:
        return True


def check_simulator(self : Validator) -> bool:
    """
    Check if the simulator (or exchange) process is still running.

    In exchange mode delegates to check_exchange(); in simulation mode checks
    for the taosim C++ simulator process.

    Returns:
        bool: True if the engine process is healthy, False otherwise
    """
    if getattr(getattr(self, 'engine', None), 'mode', 'simulation') == 'exchange':
        return check_exchange(self)

    try:
        # "NEVER SEEN A STATE" IS NOT HEALTHY ONCE THE GRACE HAS PASSED.
        #
        # engines/simulation.py sets `v.last_state_time = None` on every engine restart or
        # reconnect, so `not self.last_state_time` is the NORMAL state immediately after a restart --
        # and returning True for it unconditionally means the one condition this monitor exists to
        # catch is the one it can never see: the validator goes on logging "Simulator online!" every
        # 300s while issuing zero query rounds, and only a manual restart recovers it.
        #
        # Grace is measured from start_time, which simulation.py refreshes in the same handler that
        # clears last_state_time, so it means "since this episode began" rather than "since the
        # process started".
        if not self.last_state_time:
            # ANCHOR THE GRACE ON WHICHEVER HAPPENED LATER: the episode start, or the last time we
            # restarted the engine ourselves. start_time alone is wrong immediately after a restart --
            # it is refreshed only when a state EVENT arrives with a new episode, so a freshly resumed
            # engine is judged against the PREVIOUS episode's clock, reads as long past its grace, and
            # is declared unhealthy seconds after a perfectly good resume. restart_simulator then
            # treats that verdict as "the resume failed" and cold-starts instead.
            _ref = max(getattr(self, "start_time", None) or 0,
                       getattr(self, "_sim_restart_at", None) or 0)
            # 300s, matching the recency rule below. A literal rather than an env read: `os` is not
            # imported in this module, and a NameError here would fire inside the health check itself.
            if (time.time() - _ref) < 300:
                return True
            # PAST THE ALLOWANCE, ASK WHETHER IT IS WARMING UP OR WEDGED -- SILENCE ALONE CANNOT TELL.
            #
            # The engine publishes NO state during its grace period: SimulationManager gates the
            # publish on warmingUp(), and CheckpointManager gates the checkpoint on the same thing.
            # That period is 600 SIM-seconds, ten real minutes at 1x and far longer on a loaded box,
            # so a flat wall-clock allowance condemns every cold-started simulation minutes before it
            # could ever speak. restart_simulator reads that verdict as a failed resume and starts
            # another, which dies the same way -- and since no checkpoint exists until grace ends,
            # none of them is ever resumable, so each restart cold-starts again.
            #
            # Left alone, this repeats: each restart cold-starts, dies at the same point, and the run
            # never advances -- while every log line says the engine was restarted successfully.
            #
            # A warming engine is not silent on disk -- it writes its episode log throughout. Judge
            # PROGRESS rather than speech, and keep the unhealthy verdict for one that has stopped.
            return _engine_log_is_growing(self)
        if self.last_state_time >= time.time() - 300:
            return True
        try:
            pm2_result = subprocess.run(
                ['pm2', 'jlist'],
                capture_output=True,
                text=True,
                timeout=10.0
            )
            pm2_json = pm2_result.stdout
            pm2_js = json.loads(pm2_json) if pm2_json else []
        except subprocess.TimeoutExpired:
            bt.logging.error("PM2 jlist timed out after 10s during health check")
            return False
        except json.JSONDecodeError as e:
            bt.logging.error(f"Failed to parse PM2 JSON during health check: {e}")
            pm2_js = []
        pm2_processes = {p['name']: p for p in pm2_js}
        if 'simulator' in pm2_processes:
            status = pm2_processes['simulator']['pm2_env']['status']
            if status != 'online':
                self.pagerduty_alert(
                    f"Simulator process (PM2) has stopped! Status={status}"
                )
                return False
            _page_silent_engine(self, "Simulator", status)
            return True
        found = False
        try:
            for proc in psutil.process_iter(['cmdline']):
                cmdline = ' '.join(proc.info['cmdline'] or [])
                if _is_simulator_cmdline(cmdline):
                    found = True
                    break
        except Exception as e:
            bt.logging.error(f"Error checking simulator processes: {e}")
            return False

        if not found:
            self.pagerduty_alert("Simulator process (No PM2) has stopped!")
            return False

        _page_silent_engine(self, "Simulator", "running")
        return True
    except Exception as ex:
        bt.logging.error(f"Error during simulator health check: {ex}")
        bt.logging.error(traceback.format_exc())
        return False


# SL/TP service helpers (check / notify-sim-dir / restart) live in an optional component that is
# not part of this tree; the call sites below are guarded.
# Optional component; not part of this tree.