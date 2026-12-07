"""The validator tells a miner about an instruction dropped at admission with an EDA notice on the next state update,
but only when the dial neuron.drop_notices is on. A miner whose state model does not list the EDA kind rejects the
whole state that carries one, so the dial ships off: the drops are still recorded, counted and ingested, and the
notices wait until the miners' models carry the kind."""
import argparse
from types import SimpleNamespace

from taos.im.validator import forward


def _validator(drop_notices=None):
    neuron = SimpleNamespace() if drop_notices is None else SimpleNamespace(drop_notices=drop_notices)
    return SimpleNamespace(miner_stats={}, step=12, config=SimpleNamespace(neuron=neuron))


def _drops():
    return {"validation_stats": {"drops": [{"uid": 3, "book": 1, "type": "PLACE_ORDER_MARKET", "reason": "per_book_cap"}]}}


def test_the_dial_ships_off():
    from taos.im.config import add_im_validator_args
    p = argparse.ArgumentParser()
    add_im_validator_args(None, p)
    dial = next(a for a in p._actions if "--neuron.drop_notices" in a.option_strings)
    assert dial.default == 0


def test_a_validator_without_the_dial_records_the_drop_and_sends_no_notice():
    v = _validator()
    forward.update_dropped_stats(v, _drops())
    synapse = SimpleNamespace(notices={3: [{"y": "RDPOL", "o": 9}]}, timestamp=5)
    forward.inject_admission_drop_notices(v, synapse)
    assert synapse.notices == {3: [{"y": "RDPOL", "o": 9}]}, "no EDA notice while the dial is off"
    assert not getattr(v, "_admission_drops_round", None), "the round's drops are taken all the same"


def test_the_dial_off_sends_no_notice_and_on_sends_it():
    v = _validator(0)
    forward.update_dropped_stats(v, _drops())
    synapse = SimpleNamespace(notices=None, timestamp=5)
    forward.inject_admission_drop_notices(v, synapse)
    assert synapse.notices is None
    v = _validator(1)
    forward.update_dropped_stats(v, _drops())
    forward.inject_admission_drop_notices(v, synapse)
    assert synapse.notices == {3: [{"y": "EDA", "t": 5, "a": 3, "b": 1, "k": "PLACE_ORDER_MARKET", "m": "per_book_cap",
                                    "n": 1, "r": 12}]}
