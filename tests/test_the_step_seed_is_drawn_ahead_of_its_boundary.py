# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The step seed drawn a few states ahead of its boundary (--simulation.seeding.early_steps).

Off (0, the default), the batch answering the state whose reply window crosses a seed boundary waits for a drand round
scheduled after that window closed, so the round is held while drand publishes. With early_steps n, the draw starts at
the state n steps before that one, with the round scheduled after its own reply window closed and the same sources, and
runs in the background. Every batch from then until the boundary's state carries the value once it is in (the engine
keeps the newest seed delivered since a book's last seed step, and a resume finds it again); the boundary's state waits
only if the draw is late, records the seed once at its own time as today, and the next boundary's draw starts only
after it. A draw that failed, or none started (the validator restarted inside the lead), falls back to the draw at the
boundary. The lead stays below the shortest seed interval's steps.
"""
import argparse
import asyncio
from types import SimpleNamespace

from taos.im.validator import fundamental_seed as fs

S = 10 ** 9


def _validator(tmp_path, early=0):
    run_dir = tmp_path / "20261209_120000"
    run_dir.mkdir()
    seeding = SimpleNamespace(drand=True, early_steps=early)
    return SimpleNamespace(simulation=SimpleNamespace(publish_interval=S, logDir=str(run_dir)),
                           config=SimpleNamespace(simulation=SimpleNamespace(seeding=seeding))), run_dir


async def _no_latest():
    return None


class _Draw:
    """A seed_fn whose draw finishes when released, recording the reply-window close it was asked for."""

    def __init__(self, fail=False):
        self.calls, self.release, self.fail = [], asyncio.Event(), fail

    async def __call__(self, closed_at, http_get, chain_get, now=None, sleep=None, min_round=0):
        self.calls.append(closed_at)
        await self.release.wait()
        if self.fail:
            raise RuntimeError("drand unreachable")
        return 77, b"\xcd" * 32, "drand"


def _attach(v, ts, draw, closed_at=None):
    return fs.attach(v, {"responses": [ts]}, ts, closed_at=float(ts // S) if closed_at is None else closed_at,
                     seed_fn=draw, latest_fn=_no_latest)


def test_off_by_default_the_boundary_state_draws_as_today(tmp_path):
    v, run_dir = _validator(tmp_path)

    async def main():
        draw = _Draw()
        draw.release.set()
        assert await _attach(v, 26 * S, draw) == {"responses": [26 * S]}
        assert draw.calls == [], "nothing drawn ahead with the lead off"
        out = await _attach(v, 29 * S, draw)
        assert out["seed"][0] == 77 and draw.calls == [29.0]
    asyncio.run(main())
    assert (run_dir / "fundamental_seed.csv").read_text().endswith(f",{29 * S}\n")


def test_drawn_ahead_the_value_rides_every_batch_to_the_boundary_and_is_recorded_once(tmp_path):
    v, run_dir = _validator(tmp_path, early=3)

    async def main():
        draw = _Draw()
        assert await _attach(v, 25 * S, draw) == {"responses": [25 * S]}
        assert await _attach(v, 26 * S, draw) == {"responses": [26 * S]}, "started, not yet in"
        await asyncio.sleep(0)
        assert draw.calls == [26.0], "the draw starts at the state three steps before the boundary's"
        draw.release.set()
        await asyncio.sleep(0)
        seeds = [(await _attach(v, ts * S, draw)).get("seed") for ts in (27, 28, 29)]
        assert seeds[0] is not None and seeds[0] == seeds[1] == seeds[2] and seeds[0][0] == 77
        assert await _attach(v, 30 * S, draw) == {"responses": [30 * S]}
        assert draw.calls == [26.0], "one draw for the boundary"
    asyncio.run(main())
    assert (run_dir / "fundamental_seed.csv").read_text().count("\n") == 1
    assert (run_dir / "fundamental_seed.csv").read_text().endswith(f",{29 * S}\n"), "recorded at the boundary's state"
    assert v.fundamental_seed_sources.get("drand") == 1


def test_a_late_draw_is_waited_for_at_the_boundary_only(tmp_path):
    v, _ = _validator(tmp_path, early=2)

    async def main():
        draw = _Draw()
        await _attach(v, 27 * S, draw)
        assert await _attach(v, 28 * S, draw) == {"responses": [28 * S]}, "not in yet: nothing sent"
        boundary = asyncio.create_task(_attach(v, 29 * S, draw))
        await asyncio.sleep(0)
        assert not boundary.done(), "the boundary's state waits for the late draw"
        draw.release.set()
        out = await boundary
        assert out["seed"][0] == 77 and draw.calls == [27.0]
    asyncio.run(main())


def test_without_an_early_draw_or_after_a_failed_one_the_boundary_draws_itself(tmp_path):
    v, _ = _validator(tmp_path, early=3)

    async def main():
        draw = _Draw()
        draw.release.set()
        out = await _attach(v, 29 * S, draw)
        assert out["seed"][0] == 77 and draw.calls == [29.0], "none started: drawn at the boundary as today"

        failing = _Draw(fail=True)
        failing.release.set()
        await _attach(v, 56 * S, failing)
        await asyncio.sleep(0)
        assert await _attach(v, 57 * S, failing) == {"responses": [57 * S]}, "a failed draw sends nothing"
        fresh = _Draw()
        fresh.release.set()
        out = await _attach(v, 59 * S, fresh)
        assert out["seed"][0] == 77 and fresh.calls == [59.0], "the boundary draws again after a failed early draw"
    asyncio.run(main())


def test_the_lead_stays_below_the_shortest_interval():
    v = SimpleNamespace(simulation=SimpleNamespace(publish_interval=S),
                        config=SimpleNamespace(simulation=SimpleNamespace(seeding=SimpleNamespace(early_steps=50))))
    assert fs.early_steps(v, (30 * S,)) == 29
    v.config.simulation.seeding.early_steps = 0
    assert fs.early_steps(v, (30 * S,)) == 0


def test_the_draw_starts_two_states_ahead_by_default_and_0_turns_it_off():
    from taos.im.config.simulation import add_simulation_args
    parser = argparse.ArgumentParser()
    add_simulation_args(None, parser)
    known, _ = parser.parse_known_args([])
    assert getattr(known, "simulation.seeding.early_steps") == 2
    off, _ = parser.parse_known_args(["--simulation.seeding.early_steps", "0"])
    assert getattr(off, "simulation.seeding.early_steps") == 0


def test_a_draw_is_taken_only_at_the_boundary_it_was_started_for(tmp_path):
    """Two seed intervals whose boundaries differ: a boundary reached first draws for itself and the early draw stays
    for its own."""
    v, _ = _validator(tmp_path, early=3)
    v.simulation.asset_classes = lambda: [SimpleNamespace(config=SimpleNamespace(fp_seed_interval=30 * S)),
                                          SimpleNamespace(config=SimpleNamespace(fp_seed_interval=28 * S))]

    async def main():
        early = _Draw()
        early.release.set()
        await _attach(v, 26 * S, early)  # starts the draw for 29 (the 30 s boundary)
        await asyncio.sleep(0)
        own = _Draw()
        own.release.set()
        out = await _attach(v, 27 * S, own)  # 28 s boundary in (27, 28]: draws for itself
        assert own.calls == [27.0] and out["seed"][0] == 77
        assert v.fundamental_seed_early is not None and v.fundamental_seed_early["boundary"] == 29 * S
    asyncio.run(main())
