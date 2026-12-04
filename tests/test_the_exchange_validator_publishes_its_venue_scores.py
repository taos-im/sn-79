"""An exchange validator publishes the per-uid scores it would set as its own weights, for the simulation validator's
combine: each uid's share of its scores (summing to 1 over the uids it scores, a uid scored 0 published as 0), with the
round, the chain block and the time they were computed. Observe mode and a simulation validator publish none."""
import pytest

from taos.im.validator.venue_scores import publishes_venue_scores, venue_score_payload, venue_scores


def test_the_shares_sum_to_one_and_a_zero_score_is_published_as_zero():
    shares = venue_scores([0.0, 3.0, 1.0, 0.0], [0, 1, 2, 3])
    assert shares == {0: 0.0, 1: 0.75, 2: 0.25, 3: 0.0}
    assert sum(shares.values()) == pytest.approx(1.0)


def test_a_uid_beyond_the_score_vector_or_a_negative_score_reads_zero():
    shares = venue_scores([2.0, -1.0], [0, 1, 5])
    assert shares == {0: 1.0, 1: 0.0, 5: 0.0}


def test_no_positive_score_publishes_every_uid_at_zero():
    assert venue_scores([0.0, 0.0], [0, 1]) == {0: 0.0, 1: 0.0}


def test_the_payload_carries_the_shares_and_the_three_stamps():
    payload = venue_score_payload([1.0, 1.0], [0, 1], round_=42, block=8522613, ts=1795600000.5)
    assert payload == {"uids": {"0": 0.5, "1": 0.5}, "round": 42, "block": 8522613, "ts": 1795600000.5}


@pytest.mark.parametrize("mode, observe, expected", [
    ("exchange", False, True),
    ("exchange", True, False),
    ("simulation", False, False),
    ("simulation", True, False),
])
def test_only_a_trading_exchange_validator_publishes(mode, observe, expected):
    assert publishes_venue_scores(mode, observe) is expected


def _validator(mode="exchange", observe=False, scores=(0.0, 2.0, 2.0), step=7, block=100):
    from types import SimpleNamespace
    return SimpleNamespace(engine=SimpleNamespace(mode=mode), config=SimpleNamespace(neuron=SimpleNamespace(observe=observe)),
                           scores=list(scores), step=step, current_block=block)


def test_a_mapping_of_scores_reads_like_a_vector():
    assert venue_scores({0: 1.0, 3: 3.0}, [0, 3, 9]) == {0: 0.25, 3: 0.75, 9: 0.0}


def test_the_validator_payload_and_stamps_come_from_its_scores_step_and_block():
    from taos.im.validator.venue_scores import venue_payload_for, venue_score_stamps
    v = _validator()
    assert venue_payload_for(v, now=5.0) == {"uids": {"0": 0.0, "1": 0.5, "2": 0.5}, "round": 7, "block": 100, "ts": 5.0}
    assert venue_score_stamps(v, now=5.0) == [("venue_score_round", 7.0), ("venue_score_block", 100.0),
                                              ("venue_score_ts", 5.0)]


@pytest.mark.parametrize("mode, observe", [("exchange", True), ("simulation", False)])
def test_observe_mode_and_a_simulation_validator_publish_nothing(mode, observe):
    from taos.im.validator.venue_scores import venue_payload_for, venue_score_stamps
    v = _validator(mode=mode, observe=observe)
    assert venue_payload_for(v) is None and venue_score_stamps(v) == []


def test_a_torch_score_vector_is_read_as_the_validator_holds_it():
    import torch
    from taos.im.validator.venue_scores import venue_payload_for
    v = _validator(scores=())
    v.scores = torch.tensor([1.0, 0.0, 3.0])
    assert venue_payload_for(v, now=1.0)["uids"] == {"0": 0.25, "1": 0.0, "2": 0.75}
