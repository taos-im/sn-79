"""The validator's push to the data service carries only the account entries that changed since its last push, once
the service has shown it applies them.

The engine sends a state only the (agent, book) entries that changed (dirtyAccountsOnly); the validator fills the rest
from its kept copy. A push covers every state since the one before it, so a delta is the union of those states'
entries, each read from the push's own full accounts. A push is full at the start, until the service answers that it
applied one (X-Accounts-Applied: an older service never sends it and would read a delta as the whole set), after a
push the service did not apply (a non-200, or full_needed), every RESYNC_EVERY pushes, after the validator asks the
engine for every account, and after a state that listed every account. Pushes go out in order, each after the one
before it has been answered; one whose turn comes with more than MAX_WAITING others behind it sends no accounts and
hands its entries to the next. Off unless the push_deltas lever is named on: the push is then today's."""
import asyncio

import pytest

from taos.im.validator import delta_push as dp


def _acc(*pairs, v=1.0):
    out = {}
    for uid, book in pairs:
        out.setdefault(uid, {})[book] = {"bb": v, "f": {"m": 0.0, "t": 0.0}}
    return out


FULL = _acc(*[(u, b) for u in (1, 2, 3) for b in (0, 1)])


def _applied(chain, fields, status=200, body=None):
    chain.record(status, {"X-Accounts-Applied": str(fields["accounts_seq"])} if status == 200 else {}, body or {})


def test_the_first_push_is_full_and_starts_a_chain():
    chain = dp.AccountsChain(epoch="e1")
    chain.note_state(_acc((1, 0)), dirty_only=True, book_fees={0: {"m": 1, "t": 2}})
    fields, headers = chain.decide(chain.take_keys(), FULL)
    assert fields["accounts_mode"] == "full" and fields["accounts"] is FULL
    assert fields["accounts_epoch"] == "e1" and fields["accounts_seq"] == 1 and "accounts_base" not in fields
    assert headers == {"X-Accounts-Mode": "full", "X-Accounts-Epoch": "e1", "X-Accounts-Seq": "1"}


def test_a_delta_follows_an_applied_push_with_only_the_changed_entries():
    chain = dp.AccountsChain(epoch="e1")
    fields, _ = chain.decide(chain.take_keys(), FULL)
    _applied(chain, fields)
    chain.note_state(_acc((1, 0)), dirty_only=True, book_fees={0: {"m": 1, "t": 2}})
    chain.note_state(_acc((2, 1)), dirty_only=True, book_fees={0: {"m": 3, "t": 4}})
    fields, headers = chain.decide(chain.take_keys(), FULL)
    assert fields["accounts_mode"] == "delta"
    assert fields["accounts"] == {1: {0: FULL[1][0]}, 2: {1: FULL[2][1]}}
    assert fields["accounts_seq"] == 2 and fields["accounts_base"] == 1
    assert fields["book_fees"] == {0: {"m": 3, "t": 4}}, "the newest state's shared rates"
    assert headers["X-Accounts-Mode"] == "delta" and headers["X-Accounts-Base"] == "1"


def test_without_the_services_word_every_push_stays_full():
    chain = dp.AccountsChain(epoch="e1")
    fields, _ = chain.decide(chain.take_keys(), FULL)
    chain.record(200, {}, {})
    chain.note_state(_acc((1, 0)), dirty_only=True, book_fees={})
    fields, _ = chain.decide(chain.take_keys(), FULL)
    assert fields["accounts_mode"] == "full"


@pytest.mark.parametrize("status, body", [(503, {}), (200, {"accounts": "full_needed"})])
def test_a_push_the_service_did_not_apply_is_followed_by_a_full_one(status, body):
    chain = dp.AccountsChain(epoch="e1")
    fields, _ = chain.decide(chain.take_keys(), FULL)
    _applied(chain, fields)
    chain.note_state(_acc((1, 0)), dirty_only=True, book_fees={})
    fields, _ = chain.decide(chain.take_keys(), FULL)
    chain.record(status, {}, body)
    fields, _ = chain.decide(chain.take_keys(), FULL)
    assert fields["accounts_mode"] == "full" and fields["accounts_seq"] == 3


def test_asking_the_engine_for_every_account_or_a_whole_state_makes_the_next_push_full():
    for trigger in ("ask", "whole"):
        chain = dp.AccountsChain(epoch="e1")
        fields, _ = chain.decide(chain.take_keys(), FULL)
        _applied(chain, fields)
        if trigger == "ask":
            chain.ask_full()
        else:
            chain.note_state(FULL, dirty_only=False, book_fees={})
        fields, _ = chain.decide(chain.take_keys(), FULL)
        assert fields["accounts_mode"] == "full", trigger


def test_every_resync_every_pushes_one_is_full():
    chain = dp.AccountsChain(epoch="e1", resync_every=3)
    modes = []
    for _ in range(7):
        fields, _ = chain.decide(chain.take_keys(), FULL)
        modes.append(fields["accounts_mode"])
        _applied(chain, fields)
    assert modes == ["full", "delta", "delta", "full", "delta", "delta", "full"]


def test_an_agent_gone_since_the_last_push_is_named_with_its_reason():
    chain = dp.AccountsChain(epoch="e1")
    fields, _ = chain.decide(chain.take_keys(), FULL)
    _applied(chain, fields)
    now = {1: FULL[1], 2: FULL[2]}
    fields, _ = chain.decide(chain.take_keys(), now, deregistered={3})
    assert fields["accounts_removed"] == [{"uid": 3, "reason": "deregistered"}]
    _applied(chain, fields)
    fields, _ = chain.decide(chain.take_keys(), {1: FULL[1]})
    assert fields["accounts_removed"] == [{"uid": 2, "reason": "absent"}]


def test_a_dropped_push_sends_no_accounts_and_hands_its_entries_on():
    chain = dp.AccountsChain(epoch="e1")
    fields, _ = chain.decide(chain.take_keys(), FULL)
    _applied(chain, fields)
    chain.note_state(_acc((1, 0)), dirty_only=True, book_fees={})
    dropped, headers = chain.decide(chain.take_keys(), FULL, drop=True)
    assert "accounts" not in dropped and headers == {"X-Accounts-Mode": "none"}
    chain.note_state(_acc((2, 1)), dirty_only=True, book_fees={})
    fields, _ = chain.decide(chain.take_keys(), FULL)
    assert fields["accounts_mode"] == "delta" and fields["accounts_base"] == 1 and fields["accounts_seq"] == 2
    assert fields["accounts"] == {1: {0: FULL[1][0]}, 2: {1: FULL[2][1]}}


def test_only_entries_sent_whole_count_and_keys_read_as_the_parsed_state_reads_them():
    chain = dp.AccountsChain(epoch="e1")
    chain.note_state({"7": {"3": {"bb": 1.0}, "4": {"bb": None, "f": {}}}}, dirty_only=True, book_fees={})
    assert chain.take_keys() == {(7, 3)}


def test_the_lever_off_leaves_todays_push():
    assert dp.chain_fields_wanted(lever_on=False) is False
    assert dp.chain_fields_wanted(lever_on=True) is True


def test_pushes_go_out_in_order_and_a_long_queue_drops_the_oldest_waiting():
    async def run():
        order = dp.PushOrder(max_waiting=1)
        seen = []
        t1, t2, t3 = order.ticket(), order.ticket(), order.ticket()

        async def go(t, delay):
            drop = await order.turn(t)
            await asyncio.sleep(delay)
            seen.append((t, drop))
            order.done(t)

        await asyncio.gather(go(t3, 0), go(t2, 0), go(t1, 0.05))
        return seen

    seen = asyncio.run(run())
    assert [t for t, _ in seen] == [1, 2, 3]
    assert dict(seen)[2] is True, "two behind it when its turn came: it sends no accounts"
    assert dict(seen)[1] is False and dict(seen)[3] is False
