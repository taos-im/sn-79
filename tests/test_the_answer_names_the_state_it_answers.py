"""The validator's answer names the state it answers ("answers": the state's timestamp), so the engine can tell an
answer to the state it just published from a late answer to an earlier one.

A round that outlasts the engine's reply timeout makes the engine send the state again; the validator answered the
original and the resend, the engine took the second answer for its next state, and the two ran one state apart, a
state answered twice and the next never read. The engine drops an answer that names another state
(ValidatorAnswerStateTests, ValidatorQueuePairingTests); an answer that names none is taken as before."""
from types import SimpleNamespace

import msgpack

from taos.im.validator.engines.simulation import SimulationEngine, answered_timestamp


def test_the_answered_timestamp_is_the_states_own():
    assert answered_timestamp({"timestamp": 54_280_000_000_000, "logDir": "/x"}) == 54_280_000_000_000


def test_a_state_with_no_usable_timestamp_names_none():
    assert answered_timestamp({}) is None
    assert answered_timestamp({"timestamp": "54280000000000"}) is None
    assert answered_timestamp({"timestamp": True}) is None
    assert answered_timestamp({"timestamp": -1}) is None
    assert answered_timestamp(None) is None


def _engine(ts):
    engine = object.__new__(SimulationEngine)
    engine.validator = SimpleNamespace()
    engine._ask_full_accounts = False
    engine.dirty_accounts_only = False
    engine._answering_ts = ts
    sent = []
    engine._send_bytes = sent.append
    return engine, sent


def test_the_answer_names_the_state_it_answers():
    engine, sent = _engine(54_280_000_000_000)
    engine.respond(None, {"responses": [{"agentId": 3, "type": "x"}]})
    answer = msgpack.unpackb(sent[0], raw=False)
    assert answer["answers"] == 54_280_000_000_000
    assert answer["responses"] == [{"agentId": 3, "type": "x"}]


def test_the_full_accounts_ask_names_the_state_too():
    engine, sent = _engine(54_281_000_000_000)
    engine._ask_full_accounts = True
    engine.respond(None, {"responses": []})
    answer = msgpack.unpackb(sent[0], raw=False)
    assert answer["fullAccounts"] is True
    assert answer["answers"] == 54_281_000_000_000


def test_with_no_state_read_the_answer_names_none():
    engine, sent = _engine(None)
    engine.respond(None, {"responses": []})
    assert "answers" not in msgpack.unpackb(sent[0], raw=False)


def test_receive_forgets_the_last_state_before_it_reads_the_next():
    import inspect

    src = inspect.getsource(SimulationEngine.receive)
    read = src.index("raw_bytes = await self._next_state_bytes()")
    assert src.index("self._answering_ts = None") < read
    assert src.index("self._answering_nonce = None") < read, "the nonce is forgotten too"
    assert src.index("self._answering_ts = answered_timestamp(raw_dict)") < src.index("flatten_multiasset_state(")
