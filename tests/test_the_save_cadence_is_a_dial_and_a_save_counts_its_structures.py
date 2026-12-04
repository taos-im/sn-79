# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The validator state save's cadence is a config dial, neuron.save_every_intervals (scoring intervals between saves,
12 by default: sixty simulated seconds at the five-second interval), read by schedule_save's period in place of the
SAVE_EVERY_INTERVALS environment variable, which stays as the fallback when the dial is unset. And a save counts the
bytes of each top-level structure it writes: _stream_pack fills a `sizes` dict with the packed bytes per key of the
top map, summing to the bytes written, so the state's composition is read from the log rather than guessed.
"""
import argparse
import io
import os
import sys
from types import SimpleNamespace

import msgpack

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from taos.im.config import add_im_validator_args  # noqa: E402
from taos.im.validator import persistence  # noqa: E402


def _config(argv):
    parser = argparse.ArgumentParser()
    add_im_validator_args(None, parser)
    ns = parser.parse_args(argv)
    neuron = SimpleNamespace(**{k.split(".", 1)[1]: v for k, v in vars(ns).items() if k.startswith("neuron.")})
    scoring = SimpleNamespace(interval=5_000_000_000)
    return SimpleNamespace(neuron=neuron, scoring=scoring)


def test_the_dial_defaults_to_twenty_four_intervals_and_is_set_on_the_command_line():
    # 24 from 0.6.9: two simulated minutes between saves at the five-second interval, so the save's write
    # costs the scoring service half as much of its day at 384 books as 12 did at 256
    assert persistence.save_every_intervals(_config([])) == 24
    assert persistence.save_every_intervals(_config(["--neuron.save_every_intervals", "12"])) == 12


def test_the_dial_never_goes_under_one_and_falls_back_to_the_environment_when_unset(monkeypatch):
    assert persistence.save_every_intervals(_config(["--neuron.save_every_intervals", "0"])) >= 1
    monkeypatch.setattr(persistence, "_SAVE_EVERY_INTERVALS", 7)
    cfg = _config([])
    cfg.neuron.save_every_intervals = 0
    assert persistence.save_every_intervals(cfg) == 7, "unset, the environment's value as before"
    assert persistence.save_every_intervals(SimpleNamespace()) == 7, "no neuron section at all: the fallback"


def test_schedule_saves_period_counts_the_dials_intervals():
    cfg = _config(["--neuron.save_every_intervals", "24"])
    holder = SimpleNamespace(config=cfg, last_state=SimpleNamespace(timestamp=24 * 5_000_000_000 * 3 + 1))
    assert persistence.save_period(holder) == 3
    holder.last_state.timestamp = 24 * 5_000_000_000 * 3 - 1
    assert persistence.save_period(holder) == 2
    assert "save_period(self)" in __import__("inspect").getsource(persistence.schedule_save), \
        "schedule_save reads the period through the dial"


def test_stream_pack_counts_each_top_structures_bytes_and_they_sum_to_the_total():
    data = {"step": 7, "scores": [0.1, 0.2, 0.3], "debeta_mtm": {"1": {"0": 1.5, "1": -2.0}, "2": {"3": 0.25}},
            "hotkeys": ["a" * 40, "b" * 40]}
    packer = msgpack.Packer(use_bin_type=True)
    buf = io.BytesIO()
    sizes = {}
    total = persistence._stream_pack(packer, buf.write, data, 2, sizes=sizes)
    assert total == len(buf.getvalue()) == len(msgpack.packb(data, use_bin_type=True)), "byte-identical to one pack"
    assert set(sizes) == set(data)
    header = len(packer.pack_map_header(len(data)))
    assert sum(sizes.values()) + header == total, "the keys' bytes plus the map header are the whole file"
    assert sizes["debeta_mtm"] > sizes["step"]
    assert msgpack.unpackb(buf.getvalue(), raw=False) == data


def test_stream_pack_without_sizes_is_unchanged():
    data = {"a": [1, 2, 3], "b": {"c": 1}}
    packer = msgpack.Packer(use_bin_type=True)
    buf = io.BytesIO()
    total = persistence._stream_pack(packer, buf.write, data, 2)
    assert total == len(msgpack.packb(data, use_bin_type=True))


def test_the_largest_structures_line_names_the_biggest_first():
    line = persistence.largest_structures_line({"a": 10, "b": 3_000_000, "c": 500_000}, total=3_510_010, top=2)
    assert line.startswith("3.5 MB:")
    assert "b 3.0 MB" in line and "c 0.5 MB" in line and "a " not in line
