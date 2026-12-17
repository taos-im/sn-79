"""
validator/engines/base.py

Canonical state envelope and protocol abstraction for the unified validator.
Both SimulationEngine and ExchangeEngine produce NormalizedState; all
scoring logic in validator.py consumes only NormalizedState and never
branches on mode below handle_state().
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Canonical trade event
# ─────────────────────────────────────────────────────────────────────────────

def resolve_trade_roles(uid, signal_idx, maker_candidates, counterparty=None):
    """(maker_uid, taker_uid) for a fill, from what the ENGINE stated about it.

    The engine distinguishes the two kinds of LOB signal:

        signal_index is not None -- derived from an instruction submitted this batch, so this
                                    agent was the AGGRESSOR: it is the taker.
        signal_index is None     -- a trade-feed signal: this agent's RESTING order was filled
                                    by a crossing aggressor, so it is the maker.

    An absent side means the POOL. Settlement is always against the pool and funds never move
    agent to agent, so the pool is a real counterparty, and because exactly one side is ever
    absent the representation is unambiguous.

    Two assumptions would be wrong here. `taker_uid = uid` unconditionally would record a
    resting fill's agent as the taker, the opposite of what happened. And
    `maker_uid = uid` as the no-counterparty fallback would publish the agent as its own
    counterparty (Ma = Ta on the notice) while the recorded trade carries no maker, so two
    surfaces would disagree about one fill.

    `counterparty` is the OTHER side as the engine stated it (Signal.counterparty_agent_id,
    populated from the trade context's aggressingAgentId). When present it is used directly and
    the candidate list is ignored: the engine holds this fact, so deriving it here would be
    inventing an answer to a question already answered. The candidate fallback remains only for
    signals that predate the field.

    Args:
        uid: The uid the signal belongs to.
        signal_idx: The engine's signal index; None means a resting-order fill.
        maker_candidates: Uids that could be the maker.
        counterparty: The other side as the engine stated it.

    Returns:
        tuple: ``(maker_uid, taker_uid)``.
    """
    if counterparty is not None and counterparty != uid:
        return ((uid, counterparty) if signal_idx is None else (counterparty, uid))
    others = [c for c in (maker_candidates or []) if c is not None and c != uid]
    if signal_idx is None:
        # This agent was resting. The aggressor is whoever crossed it; absent that, the pool.
        return uid, (others[0] if others else None)
    return (others[0] if others else None), uid


@dataclass
class NormalizedTradeEvent:
    """
    Single canonical trade event in the format _update_trade_volumes() expects.

    Matches the simulation's ET notice dict exactly so that function needs
    zero changes. to_notice_dict() produces the {'y':'ET', 'b':..., ...}
    format directly.

    book_id  — simulation: book index  |  exchange: netuid
    side     — 0 = buy, 1 = sell
    maker_uid / taker_uid — order ROLE, as the engine determined it. taker is the aggressing
        side; maker is the resting side, or None when the fill was against the pool and there
        is no agent counterparty. Settlement is always against the pool and funds never move
        agent to agent, so an absent maker is the normal case for a marketable order, and it
        must never be filled in with the taker's own uid: doing so publishes the miner as its
        own counterparty (Ma = Ta on the notice) while the recorded trade carries no maker. The
        engine is the source of truth for this; nothing downstream
        should re-derive it.
    """
    book_id:   int
    quantity:  float
    price:     float
    side:      int
    maker_uid: Optional[int]
    taker_uid: int
    maker_fee: float
    taker_fee: float
    timestamp:           int     = field(default_factory=lambda: int(time.time_ns()))
    order_id:            Optional[str] = field(default=None)   # truncated display id
    order_uuid:          Optional[str] = field(default=None)   # full exchange-API UUID ('xo' on notices)
    close_reason:        Optional[str] = field(default=None)   # 'SL' | 'TP' | None
    linked_order_id:     Optional[int] = field(default=None)   # originating LOB order id
    # Engine-minted trade id. Without it this event could not be matched against the
    # reconciled fill for the same trade, so the two reached the UI as separate fills
    # (one with an id, one without) and rendered twice.
    trade_id:            Optional[int] = field(default=None)
    # The two orders that met. Consumers index these directly ('Ti'/'Mi' in
    # protocol/models.py::from_json), and they are how the service and UI tie a fill back to the order it
    # filled. Zero where the producer does not know them: a pre-settlement trade event is raised before
    # reconciliation names the orders.
    taker_order_id:      int = 0
    maker_order_id:      int = 0
    # Settlement legs as the engine executed them. A buyer's fee is charged in BASE, rounded up to the
    # base grid, with the overshoot returned in quote; these are TRUE zeros in exchange mode, where
    # nothing is charged, so they are stated. quote_settled is emitted only when the producer knows it.
    maker_fee_base:      float = 0.0
    maker_fee_refund:    float = 0.0
    taker_fee_base:      float = 0.0
    taker_fee_refund:    float = 0.0
    quote_settled:       Optional[float] = None

    def to_notice_dict(self) -> dict:
        """This trade as the compact notice dict miners receive.

        Returns:
            dict: An ET notice carrying the trade's ids, sides, amounts and fees.
        """
        d = {
            'y':  'ET',
            't':  self.timestamp,
            'a':  self.taker_uid,
            'b':  self.book_id,
            'i':  self.trade_id,
            'c':  None,
            'Ti': self.taker_order_id,
            'Mi': self.maker_order_id,
            'q':  self.quantity,
            'p':  self.price,
            's':  self.side,
            'Ma': self.maker_uid,
            'Ta': self.taker_uid,
            'Mf': self.maker_fee,
            'Tf': self.taker_fee,
            'Mfb': self.maker_fee_base,
            'Mfr': self.maker_fee_refund,
            'Tfb': self.taker_fee_base,
            'Tfr': self.taker_fee_refund,
        }
        if self.quote_settled is not None:
            d['qs'] = self.quote_settled
        if self.close_reason is not None:
            d['cr'] = self.close_reason
        if self.linked_order_id is not None:
            d['Toi'] = self.linked_order_id
        return d


# ─────────────────────────────────────────────────────────────────────────────
# Canonical state envelope
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class NormalizedState:
    """
    Single canonical state type the validator loop operates on.

    Field mapping:
        simulation                       exchange
        ───────────────────────────────  ────────────────────────────────────
        timestamp  ← state.timestamp     block × block_time_ns
        block      ← ts // block_time_ns current chain block
        books      ← state.books         per-netuid pool state
        accounts   ← state.accounts      per-uid TAO/alpha balances from chain
        notices    ← state.notices        empty on receive; filled by execute()
        config     ← state.config        ExchangeConfig
        version    ← state.version       SPEC_VERSION

    The field names and dtypes are identical to what _update_trade_volumes(),
    _reward(), and all other validator methods already read, so those methods
    require no changes.
    """
    timestamp: int          # nanoseconds
    block:     int          # chain block number
    books:     dict         # {book_id/netuid: market state dict}
    accounts:  dict         # {uid: {book_id/netuid: balance dict}}
    notices:   dict         # {uid: [ET notice dicts]}
    config:    Any          # MarketSimulationConfig or ExchangeConfig
    version:   int
    logDir:    Any = None   # simulation log directory (preserved from raw message dict)
    pools:     dict | None = None  # {netuid: {price, tao_in, alpha_in, ...}} — exchange only


# ─────────────────────────────────────────────────────────────────────────────
# Protocol ABC
# ─────────────────────────────────────────────────────────────────────────────

class RepeatedState:
    """When an answer takes longer than the engine's receive timeout, the engine sends the state's notification
    again. Handled and answered a second time, it leaves the engine one answer behind for the rest of the run. The
    first repeat is skipped, unanswered; a further copy means the engine is still waiting (e.g. resumed from a
    checkpoint) and is answered."""

    def __init__(self):
        self.last, self.skipped = None, False

    def skip(self, timestamp) -> bool:
        if timestamp == self.last and not self.skipped:
            self.skipped = True
            return True
        self.skipped = timestamp == self.last
        self.last = timestamp
        return False


class MarketEngine(ABC):
    """
    Abstracts the three mode-specific operations in the validator loop.

    The validator calls these three methods and nothing else that is
    mode-specific.  All scoring, persistence, and weight-setting is above
    this boundary and runs identically in both modes.

    receive()  — wait for the next tick; return NormalizedState
    execute()  — act on miner responses; return trade events ([] for sim)
    respond()  — write response back (IPC write for sim, no-op for exchange)
    """

    @abstractmethod
    async def receive(self) -> tuple[Any, Optional[NormalizedState], float]:
        """
        Blocking: wait for and return the next state tick.

        Returns:
            raw_message    — original message object (passed back to respond())
            normalized     — NormalizedState, or None for lifecycle-only ticks
                             (e.g. simulation END notice — skip handle_state)
            receive_start  — time.time() when message arrived
        """

    @abstractmethod
    async def execute(
        self,
        state: NormalizedState,
        miner_responses: list,
    ) -> list[NormalizedTradeEvent]:
        """
        Act on miner responses and return canonical trade events.

        Simulation: no-op. Simulator injects trade events into the next
                    tick's state.notices itself. Returns [].
        Exchange:   send instructions to LOB engine, execute on-chain,
                    convert ExecutionResult[] → NormalizedTradeEvent[].

        Args:
            state: The block's state update.
            miner_responses: The miners' responses.

        Returns:
            list: Canonical trade events (empty in simulation mode).
        """

    @abstractmethod
    def respond(self, raw_message: Any, response: dict) -> None:
        """
        Send validator response back to whoever is waiting.

        Simulation: msgpack.packb(response) → write to /taosim-res socket.
        Exchange:   no-op (on-chain execution is the response).

        Args:
            raw_message: The request being answered.
            response: The validator response.
        """

    def ask_full_accounts(self) -> None:
        """A state was answered without being read: the next answer asks for every account in full, where the engine
        sends only the accounts that changed. The exchange engine has no account deltas."""

    def start(self) -> None:
        """Called once from validator.__init__() after base setup is done."""

    def stop(self) -> None:
        """Called from validator.cleanup()."""

    # ── Shared external-order polling ────────────────────────────────────────
    # UI/wallet-submitted orders are fetched from the data service on a
    # background task, not inline in receive(), so a slow or busy data service
    # never adds latency to the round and the per-order sr25519 verify stays off
    # the critical path. The data-service GET is an atomic destructive pop
    # (exactly-once), so faster polling cannot double-inject. receive() drains
    # the buffer with no await. _fetch_external_orders() is implemented per-engine.

    _EXTERNAL_POLL_INTERVAL = 1.0

    def _ensure_external_poller(self) -> None:
        """Start the background poll task on first call (requires a running loop). The poller's start opens the
        first round for the queued orders' delays, so the first drain after a start has an open to measure against
        instead of giving every queued order delay 0 for one round."""
        if getattr(self, "_external_poll_task", None) is None:
            import time as _time

            if getattr(self, "_round_open_ns", None) is None:
                self._round_open_ns = _time.time_ns()
                self._note_round_open(self._round_open_ns)
            self._external_poll_task = asyncio.ensure_future(self._external_orders_loop())

    _ROUND_OPENS_KEPT = 8

    def _note_round_open(self, open_ns: int) -> None:
        """Keeps the last few rounds' opens (a deque), so a queued order's delay is measured from the open of the
        round its receipt fell in, whichever that was."""
        from collections import deque

        opens = getattr(self, "_round_opens", None)
        if opens is None:
            opens = self._round_opens = deque(maxlen=self._ROUND_OPENS_KEPT)
        opens.append(int(open_ns))

    def _open_of_receipt(self, received_ns):
        """The latest kept open at or before the receipt (the open of the round the order arrived in), or None when
        the receipt is older than every kept open."""
        opens = getattr(self, "_round_opens", None) or ()
        try:
            r = int(received_ns)
        except (TypeError, ValueError):
            return None
        return max((o for o in opens if o <= r), default=None)

    async def _external_orders_loop(self) -> None:
        while True:
            try:
                instrs = await self._fetch_external_orders()
                if instrs:
                    import time as _time

                    fetched = _time.time_ns()
                    for instr in instrs:
                        if isinstance(instr, dict):
                            instr.setdefault("_fetchedNs", fetched)
                    self._external_buffer.extend(instrs)
                # Engine-specific poll hooks, when the engine defines them.
                poll_binds = getattr(self, "_poll_bind_feed", None)
                if poll_binds is not None:
                    await poll_binds()
                poll_trading_uids = getattr(self, "_poll_trading_uids", None)
                if poll_trading_uids is not None:
                    await poll_trading_uids()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                import bittensor as bt

                bt.logging.debug(f"external orders poll failed: {exc}")
            await asyncio.sleep(self._EXTERNAL_POLL_INTERVAL)

    def _drain_external_orders(self) -> list:
        """Return buffered external instructions and clear the buffer, each at the delay of its receipt.

        Sync with no await between the read and the reset, so it is atomic
        against the background poller under single-threaded asyncio.

        A queued order carries the service's receipt stamp (``receivedNs``, wall-clock nanoseconds); its delay in
        the round is how long after the previous round opened the service received it
        (delays.queued_order_delay), so it joins the queue where its receipt put it, not ahead of every miner. The
        stamp is taken off the instruction, which goes to the engine in its own dict format.
        """
        import time as _time

        from taos.im.validator.delays import MAX_INSTRUCTION_DELAY, max_instruction_delay_ns, queued_order_delay

        instrs = self._external_buffer
        self._external_buffer = []
        previous_open = getattr(self, "_round_open_ns", None)
        self._round_open_ns = _time.time_ns()
        self._note_round_open(self._round_open_ns)
        validator = getattr(self, "validator", None)
        try:
            bound = min(MAX_INSTRUCTION_DELAY, max_instruction_delay_ns(validator.config)) if validator is not None else MAX_INSTRUCTION_DELAY
        except (AttributeError, TypeError, ValueError):
            bound = MAX_INSTRUCTION_DELAY
        unstamped, late, restamped, delay_max, refused_deadline = 0, 0, 0, 0, 0
        # an order past the service's deadline at the drain is answered, never placed late: the
        # exchange engine's _refuse_drained carries the refusal to the service; an engine without one drops it
        now_ns = int(self._round_open_ns)  # this drain's open, stamped above: the clock is read once a drain
        refuse = getattr(self, "_refuse_drained", None)
        kept = []
        for instr in instrs:
            if isinstance(instr, dict):
                deadline = instr.pop("deadlineNs", None)
                try:
                    past = deadline is not None and now_ns > int(deadline)
                except (TypeError, ValueError):
                    past = False
                if past:
                    refused_deadline += 1
                    if refuse is not None:
                        refuse(instr, "not_placed_deadline")
                    continue
            kept.append(instr)
        instrs = kept
        for instr in instrs:
            if isinstance(instr, dict):
                received = instr.pop("receivedNs", None)
                fetched = instr.pop("_fetchedNs", None)
                if received is None:
                    unstamped += 1
                    open_ns = None
                else:
                    # the poller fetches every second, so a receipt from the last second before a drain is buffered
                    # after it; its delay is still its phase in the round it arrived in (the latest kept open at or
                    # before the receipt), not 0 at the head of the next round
                    open_ns = self._open_of_receipt(received)
                    try:
                        if previous_open is not None and int(received) < int(previous_open):
                            late += 1
                    except (TypeError, ValueError):
                        pass
                # a receipt stamp that is absent, malformed, before every kept open or after this open is
                # re-stamped at the fetch time (or this open), the back of the round, never 0
                try:
                    r = int(received)
                except (TypeError, ValueError):
                    r = None
                if open_ns is None or r is None or r > int(self._round_open_ns):
                    restamped += 1
                    try:
                        f = int(fetched)
                    except (TypeError, ValueError):
                        f = None
                    open_ns = previous_open if previous_open is not None else int(self._round_open_ns)
                    received = f if f is not None and open_ns <= f <= int(self._round_open_ns) else int(self._round_open_ns)
                instr["delay"] = queued_order_delay(received, open_ns, bound)
                delay_max = max(delay_max, int(instr["delay"]))
        # what this round's drain handed over, read by the validator's gauges:
        # late counts the receipts before the previous open, how often the poller lagged a drain
        # restamped counts the receipts the drain re-stamped (absent, malformed, before every kept open, in the future)
        self.queued_order_counts = {"drained": len(instrs), "unstamped": unstamped, "late": late, "restamped": restamped,
                                    "delay_max_ns": delay_max, "refused_deadline": refused_deadline}
        # the fetch's receipt verdicts since the last drain (receipts.py), as receipt_<verdict>
        from taos.im.validator import receipts

        self.queued_order_counts.update(receipts.take_counts(self))
        return instrs

    def _stop_external_poller(self) -> None:
        task = getattr(self, "_external_poll_task", None)
        if task is not None:
            task.cancel()
            self._external_poll_task = None

    @property
    @abstractmethod
    def book_ids(self) -> list[int]:
        """All active book IDs. Simulation: range(book_count). Exchange: netuids."""

    @property
    def book_count(self) -> int:
        """How many books this engine runs."""
        return len(self.book_ids)

    @property
    @abstractmethod
    def mode(self) -> str:
        """'simulation' or 'exchange'."""

    # ── Lifecycle hooks (called by validator.onStart / onEnd) ────────────────

    def on_start(self, state: Any) -> None:
        """
        Called when the engine signals a new run start.
        Simulation: triggered by 'START' system notice in receive().
        Exchange:   triggered by first valid chain state block.
        Default no-op; SimulationEngine overrides with timestamp-shift logic.
        """

    def on_end(self, state: Any) -> None:
        """
        Called when the engine signals a run end.
        Simulation: triggered by 'END' system notice in receive().
        Exchange:   triggered by graceful shutdown.
        Default no-op; SimulationEngine overrides with save + update_repo.
        """

    # ── Reset detection (called by validator.process_resets) ─────────────────

    def collect_resets(self, state: NormalizedState, pending: set) -> None:
        """
        Populate `pending` with UIDs that need scoring state reset this tick.

        Simulation: scans state.notices for RDRA/ERDRA system notices.
        Exchange:   no-op — deregistrations are detected in resync_metagraph()
                    and placed directly into validator.deregistered_uids.

        Args:
            state: The block's state update.
            pending: Set of uids to extend with reset targets.
        """

    # ── New engine interface methods ─────────────────────────────────────────

    @property
    @abstractmethod
    def effective_max_uids(self) -> int:
        """Total addressable UID count. Simulation: max_uids + benchmark. Exchange: max_uids."""

    @abstractmethod
    def initialize_structures(self) -> None:
        """Initialize all validator state structures for this mode. Called from start()."""

    @abstractmethod
    def build_simulation_state(self) -> dict:
        """Return mode-specific state dict for persistence (the 'simulation' save file)."""

    @abstractmethod
    def restore_simulation_state(self, data: dict) -> None:
        """Restore mode-specific state from dict loaded from disk."""

    @abstractmethod
    def handle_deregistration(self, uid: int, old_coldkey: str | None = None) -> None:
        """Mode-specific deregistration: zero score, flag for reset, etc.

        `old_coldkey` names the coldkey that held the slot, for engines that must retire something bound to
        it (the exchange engine retires the departed miner's settlement-proxy wallet). It is part of the
        signature HERE, not only on the implementation that needs it, because the validator calls every
        engine identically and a narrower override raises TypeError out of the metagraph resync rather
        than failing locally. Optional, because the base validator
        (taos/common/neurons/validator.py:391) calls it with uid alone.

        Args:
            uid: The deregistered uid.
            old_coldkey: The coldkey that held the slot, for engines that retire state bound to it.
        """

    @abstractmethod
    def apply_resets(self, pending: set) -> None:
        """Zero all scoring state for each UID in pending."""

    def get_extended_metagraph(self) -> Any:
        """Return metagraph extended with mode-specific virtual UIDs.
        Default: return real metagraph unchanged."""
        return self.validator.metagraph

    def on_resync_metagraph(self, old_size: int, new_size: int) -> None:
        """Called when metagraph size changes during resync. Default: no-op.

        Args:
            old_size: Metagraph size before the resync.
            new_size: Metagraph size after.
        """

    def on_tick(self, state: "NormalizedState") -> None:
        """
        Called once per state tick from handle_state(), before volume injection.
        Simulation: updates simulation_timestamp, detects logDir changes, fires
                    periodic compression and update_repo.
        Exchange:   default no-op.
        """

from taos.im.validator.engines.simulation import SimulationEngine
# ExchangeEngine is an optional exchange-mode component; not part of this tree. Consumers must import it
# explicitly, under a guard:
#   from taos.im.validator.engines.exchange import ExchangeEngine, ExchangeConfig
