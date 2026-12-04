"""The validator keeps the current run's state and one other run's, not every finished run's.

Each simulation run's validator state is its own file, validator.simulation.<network>.<run>.mp, with up to five
backups beside it, and nothing removed a run's files once its simulation ended, so finished runs piled up beside the
current two. After each save the other runs' files go, except the newest other run's (the fallback at a cold start,
which loads the most recently modified file), and leftovers of interrupted saves older than a day. The LOB state and
anything that is not a simulation validator state are left alone.
"""

import os
import time

from taos.im.validator.persistence import prune_other_run_states

NET = "finney"


def _touch(path, mtime):
    path.write_bytes(b"x")
    os.utime(path, (mtime, mtime))
    return path


def _run(tmp_path, run, mtime, backups=0):
    base = _touch(tmp_path / f"validator.simulation.{NET}.{run}.mp", mtime)
    for i in range(backups):
        _touch(tmp_path / f"{base.name}.{1000 + i}", mtime - 10 - i)
    return base


def test_other_runs_go_but_the_newest_other_run_stays(tmp_path):
    now = time.time()
    current = _run(tmp_path, "20261119_0530", now, backups=3)
    previous = _run(tmp_path, "20261116_0530", now - 3 * 86400, backups=2)
    older = _run(tmp_path, "20261113_0530", now - 6 * 86400, backups=5)
    oldest = _run(tmp_path, "20261110_0530", now - 9 * 86400, backups=1)

    removed = prune_other_run_states(current, now=now)

    left = sorted(p.name for p in tmp_path.iterdir())
    assert current.name in left and previous.name in left
    assert sum(n.startswith(previous.name + ".") for n in left) == 2, "the kept run lost its backups"
    assert sum(n.startswith(current.name + ".") for n in left) == 3, "the current run lost its backups"
    assert not any(n.startswith(older.name) or n.startswith(oldest.name) for n in left), left
    assert len(removed) == 1 + 5 + 1 + 1


def test_a_run_whose_base_file_is_gone_still_loses_its_backups(tmp_path):
    now = time.time()
    current = _run(tmp_path, "20261119_0530", now)
    previous = _run(tmp_path, "20261116_0530", now - 86400)
    orphan = tmp_path / f"validator.simulation.{NET}.20261101_0530.mp"
    _touch(tmp_path / f"{orphan.name}.1700", now - 30 * 86400)

    prune_other_run_states(current, now=now)

    assert not any(p.name.startswith(orphan.name) for p in tmp_path.iterdir())
    assert previous.exists()


def test_old_tmp_leftovers_go_and_a_fresh_one_stays(tmp_path):
    now = time.time()
    current = _run(tmp_path, "20261119_0530", now)
    stale = _touch(tmp_path / f"validator.simulation.{NET}.20261101_0530.mp.tmp", now - 2 * 86400)
    fresh = _touch(tmp_path / f"{current.name}.tmp", now - 60)

    prune_other_run_states(current, now=now)

    assert not stale.exists(), "an interrupted save's leftover of two days ago was kept"
    assert fresh.exists(), "a save in progress lost its temporary file"


def test_lob_and_exchange_states_and_other_networks_are_left_alone(tmp_path):
    now = time.time()
    current = _run(tmp_path, "20261119_0530", now)
    _run(tmp_path, "20261116_0530", now - 86400)
    _run(tmp_path, "20261113_0530", now - 2 * 86400)
    lob = _touch(tmp_path / "SIMULATION_LABEL_with_long_parameters.mp", now - 10 * 86400)
    exchange = _touch(tmp_path / f"validator.exchange.{NET}.20261101_0530.mp", now - 10 * 86400)
    other_net = _touch(tmp_path / "validator.simulation.test.20261101_0530.mp", now - 10 * 86400)
    placeholder = _touch(tmp_path / f"validator.simulation.{NET}.mp", now - 10 * 86400)

    prune_other_run_states(current, now=now)

    for kept in (lob, exchange, other_net, placeholder):
        assert kept.exists(), f"{kept.name} is not another run's simulation validator state"


def test_a_placeholder_current_keeps_the_newest_run(tmp_path):
    # Before the run's id is known the state is saved under the placeholder name; every versioned file is then
    # another run, and the newest of them is the fallback.
    now = time.time()
    current = _touch(tmp_path / f"validator.simulation.{NET}.mp", now)
    newest = _run(tmp_path, "20261116_0530", now - 86400)
    older = _run(tmp_path, "20261113_0530", now - 2 * 86400)

    prune_other_run_states(current, now=now)

    assert current.exists() and newest.exists()
    assert not older.exists()


def test_a_file_that_is_not_a_simulation_validator_state_prunes_nothing(tmp_path):
    now = time.time()
    _run(tmp_path, "20261116_0530", now - 86400)
    _run(tmp_path, "20261113_0530", now - 2 * 86400)

    assert prune_other_run_states(tmp_path / "validator.exchange.finney.20261119_0530.mp", now=now) == []
    assert len(list(tmp_path.iterdir())) == 2
