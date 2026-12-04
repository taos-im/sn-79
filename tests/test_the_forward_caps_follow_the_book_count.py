# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The exchange forward's two memory caps, the fills seen (so a redelivered fill counts once) and the cancels pending an
answer, bound per-key dicts whose size follows the book count: 200,000 was sized for 256 books, and 0.6.9's four classes
of 96 (384 books) carry one and a half times the fills and cancels, so each cap is at least 300,000."""
from taos.im.validator import forward


def test_the_caps_cover_a_384_book_layout():
    assert forward._FILL_SEEN_CAP >= 300_000
    assert forward._CANCEL_PENDING_CAP >= 300_000


def test_the_oldest_half_goes_when_a_cap_is_reached():
    keys = {}
    for i in range(10):
        forward._remember(keys, ("u", "b", i), 10)
    assert len(keys) == 10
    forward._remember(keys, ("u", "b", 10), 10)
    assert len(keys) == 6 and ("u", "b", 10) in keys and ("u", "b", 0) not in keys
