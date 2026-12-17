# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The engine's state and the validator's answer carry a nonce, so a state sent again is recognised and answered at
once from the answer already written.

The engine sends a state again when no answer reaches it within its reply timeout, and today the validator cannot tell
the resend from a new state: it queries the miners, accounts and answers a second time. The nonce is (epoch, seq): the
epoch drawn at each engine start, the seq counting the states it publishes. It rides in a 24-byte little-endian header
ahead of the msgpack in /state and is echoed ahead of the answer in /responses: b'TSN1', u32 version, u64 epoch, u64
seq. The MQ frames stay sizes, the header counted in them.

Either side may be deployed first. A state without the header (its first byte a msgpack map's: 0x80 to 0x8f, 0xde or
0xdf) takes today's path. An engine that reads headers opens with legacy states that carry the top-level key 'tsn': 1;
the validator answers such a state with the header at epoch 0, seq 0, and the engine sends headers from then on. An
engine that never offers is answered without one.
"""
import struct

MAGIC = b"TSN1"
VERSION = 1
OFFER_KEY = "tsn"
_HEADER = struct.Struct("<4sIQQ")
HEADER_SIZE = _HEADER.size
LEGACY_NONCE = (0, 0)


def is_legacy(data: bytes) -> bool:
    """Whether the bytes open as a msgpack map, the shape of every state and answer without a header."""
    if not data:
        return False
    first = data[0]
    return 0x80 <= first <= 0x8F or first in (0xDE, 0xDF)


def split(data: bytes) -> tuple[tuple[int, int] | None, bytes]:
    """The nonce a state carries and its msgpack; a state without the header has no nonce and is left whole."""
    if len(data) >= HEADER_SIZE and data[:4] == MAGIC:
        _, _, epoch, seq = _HEADER.unpack_from(data)
        return (epoch, seq), data[HEADER_SIZE:]
    return None, data


def header(nonce: tuple[int, int]) -> bytes:
    epoch, seq = nonce
    return _HEADER.pack(MAGIC, VERSION, epoch, seq)


def offered(raw_dict) -> bool:
    """A legacy state from an engine that reads headers: the top-level key 'tsn' holding the integer 1."""
    if not isinstance(raw_dict, dict):
        return False
    value = raw_dict.get(OFFER_KEY)
    return isinstance(value, int) and not isinstance(value, bool) and value == 1


def answering_nonce(nonce, raw_dict):
    """The nonce the answer carries: the state's own, the zero nonce for an offered legacy state, else none."""
    if nonce is not None:
        return nonce
    return LEGACY_NONCE if offered(raw_dict) else None


class Handshake:
    """The last state answered and the one being answered. classify() reads a state's nonce against them: 'repeat'
    for the state last answered (re-send its answer), 'retry' for the one begun whose answer was never written (the
    answer failed, or was never made: a state is read only after the last round ended, so it is answered afresh rather
    than left waiting), 'new' otherwise. A legacy state has no nonce and is always new."""

    def __init__(self) -> None:
        self.answered = None
        self.answer_size = None
        self.in_flight = None
        self.reanswered = 0
        self.retried = 0

    def classify(self, nonce) -> str:
        if nonce is None:
            return "new"
        if nonce == self.answered and self.answer_size is not None:
            return "repeat"
        if nonce == self.in_flight:
            return "retry"
        return "new"

    def begin(self, nonce) -> None:
        self.in_flight = nonce

    def done(self, nonce, size: int) -> None:
        """The answer to `nonce` is written, `size` bytes. A legacy answer (no nonce, or the zero nonce) leaves the
        last nonce answered as it was: it cannot be matched."""
        self.in_flight = None
        if nonce is not None and nonce != LEGACY_NONCE:
            self.answered = nonce
            self.answer_size = size
