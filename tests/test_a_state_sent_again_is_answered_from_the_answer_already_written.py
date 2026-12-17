"""A state the engine sends again is answered at once from the answer already written, not taken for a new state
(the engine nonce).

A missed handshake leaves both sides waiting until the engine's receive timeout, and without a nonce the engine's
resends hand the validator states it has already answered, each queried, accounted and answered again. With the nonce the engine's state carries (epoch, seq) in a 24-byte header ahead of the
msgpack (little-endian: b'TSN1', u32 version, u64 epoch, u64 seq), and the validator's answer echoes it. A state whose
(epoch, seq) the validator has already answered is answered again by re-sending the answer's frame, the answer still
being in /responses. One that arrives again before its answer was written (the answer failed, or was never made: the
validator reads a state only after the last round ended) is answered afresh, so a failed answer cannot stall the run on
the engine's resends. A legacy state (a first
byte 0x80 to 0x8f, 0xde or 0xdf, msgpack's maps) takes today's path; one that carries the top-level key 'tsn': 1 comes
from an engine that reads headers, and its answer carries the header with epoch 0, seq 0, after which the engine
switches to headers. An engine that never offers gets a legacy answer, so either side can be deployed first."""
import asyncio
from types import SimpleNamespace

import msgpack
import pytest

from taos.im.validator import engine_handshake as hs
from taos.im.validator.engines.simulation import SimulationEngine


def test_the_header_is_24_little_endian_bytes():
    h = hs.header((7, 300))
    assert len(h) == hs.HEADER_SIZE == 24
    assert h == b"TSN1" + (1).to_bytes(4, "little") + (7).to_bytes(8, "little") + (300).to_bytes(8, "little")


def test_a_header_bearing_state_splits_into_its_nonce_and_its_msgpack():
    payload = msgpack.packb({"timestamp": 5})
    nonce, body = hs.split(hs.header((7, 300)) + payload)
    assert nonce == (7, 300) and body == payload


@pytest.mark.parametrize("n_keys", [1, 15, 16, 70000])
def test_a_legacy_state_has_no_nonce_and_is_left_whole(n_keys):
    payload = msgpack.packb({str(i): 0 for i in range(n_keys)})
    assert payload[0] in (0x80 + n_keys if n_keys < 16 else None, 0xDE, 0xDF)
    assert hs.is_legacy(payload)
    assert hs.split(payload) == (None, payload)


def test_only_an_integer_one_under_tsn_is_an_offer():
    assert hs.offered({"tsn": 1, "timestamp": 5})
    assert not hs.offered({"timestamp": 5})
    assert not hs.offered({"tsn": True})
    assert not hs.offered({"tsn": "1"})
    assert not hs.offered(None)


def test_a_state_answered_is_a_repeat_one_left_unanswered_is_retried_and_others_are_new():
    h = hs.Handshake()
    assert h.classify((1, 5)) == "new"
    h.begin((1, 5))
    assert h.classify((1, 5)) == "retry", "its answer was never written: answered afresh, not dropped"
    h.done((1, 5), 1234)
    assert h.classify((1, 5)) == "repeat" and h.answer_size == 1234
    assert h.classify((1, 6)) == "new"
    assert h.classify((2, 5)) == "new", "a new engine start is a new stream"
    assert h.classify(None) == "new", "a legacy state is never matched"
    h.begin(None)
    h.done((0, 0), 99)
    assert h.classify((1, 5)) == "repeat", "a legacy answer leaves the last nonce answered as it was"


def _engine(frames):
    engine = object.__new__(SimulationEngine)
    engine.validator = SimpleNamespace()
    engine._ask_full_accounts = False
    engine.dirty_accounts_only = False
    engine._answering_ts = None
    queue = list(frames)

    async def recv():
        return queue.pop(0)

    engine._recv_bytes = recv
    engine.reanswers = []
    engine._resend_answer = lambda size: engine.reanswers.append(size) or True
    sent = []
    engine._send_bytes = sent.append
    return engine, sent


def test_a_repeated_state_is_answered_again_without_being_read_as_a_new_one():
    state_5 = hs.header((1, 5)) + msgpack.packb({"timestamp": 5})
    state_6 = hs.header((1, 6)) + msgpack.packb({"timestamp": 6})
    engine, sent = _engine([state_5, state_5, state_6])
    first = asyncio.run(engine._next_state_bytes())
    assert hs.split(first)[0] == (1, 5)
    engine._answering_nonce = (1, 5)
    engine.respond(None, {"responses": []})
    second = asyncio.run(engine._next_state_bytes())
    assert hs.split(second)[0] == (1, 6), "the repeat of 5 was not handed on"
    assert engine.reanswers == [len(sent[0])], "it was answered with the frame of the answer already written"
    assert engine._handshake.reanswered == 1


def test_a_state_sent_again_before_its_answer_was_written_is_answered_afresh():
    state_5 = hs.header((1, 5)) + msgpack.packb({"timestamp": 5})
    state_6 = hs.header((1, 6)) + msgpack.packb({"timestamp": 6})
    engine, sent = _engine([state_5, state_5, state_6])
    asyncio.run(engine._next_state_bytes())
    again = asyncio.run(engine._next_state_bytes())
    assert hs.split(again)[0] == (1, 5), "handed on again, so the run answers it instead of stalling"
    assert engine._handshake.retried == 1 and engine.reanswers == []
    engine._answering_nonce = (1, 5)
    engine.respond(None, {"responses": []})
    assert hs.split(asyncio.run(engine._next_state_bytes()))[0] == (1, 6)


def test_a_respond_that_fails_before_writing_does_not_stall_the_resends():
    state_5 = hs.header((1, 5)) + msgpack.packb({"timestamp": 5})
    state_6 = hs.header((1, 6)) + msgpack.packb({"timestamp": 6})
    engine, sent = _engine([state_5, state_5, state_5, state_6])

    def broken(_):
        raise OSError("the response queue is gone")
    engine._send_bytes = broken
    asyncio.run(engine._next_state_bytes())
    engine._answering_nonce = (1, 5)
    engine.respond(None, {"responses": []})  # logs the error and writes nothing
    engine._send_bytes = sent.append
    again = asyncio.run(engine._next_state_bytes())
    assert hs.split(again)[0] == (1, 5), "the resend after the failed answer is answered, every time it comes"
    engine.respond(None, {"responses": []})
    assert len(sent) == 1 and hs.split(sent[0])[0] == (1, 5)
    assert hs.split(asyncio.run(engine._next_state_bytes()))[0] == (1, 6)
    assert engine.reanswers == [len(sent[0])], "once written, a further resend is a repeat"


def test_the_answer_carries_the_states_nonce_and_a_legacy_answer_none():
    engine, sent = _engine([])
    engine._answering_nonce = (1, 5)
    engine.respond(None, {"responses": [{"agentId": 3, "type": "x"}]})
    nonce, body = hs.split(sent[0])
    assert nonce == (1, 5)
    assert msgpack.unpackb(body, raw=False)["responses"] == [{"agentId": 3, "type": "x"}]
    engine._answering_nonce = None
    engine.respond(None, {"responses": []})
    assert hs.split(sent[1])[0] is None and hs.is_legacy(sent[1])


def test_an_offered_legacy_state_is_answered_with_the_zero_header():
    assert hs.answering_nonce(None, {"tsn": 1}) == (0, 0)
    assert hs.answering_nonce(None, {"timestamp": 5}) is None
    assert hs.answering_nonce((1, 5), {"tsn": 1}) == (1, 5)
