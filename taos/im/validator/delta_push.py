# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The push to the data service carries only the account entries that changed since the push before it.

The engine sends each state only the (agent, book) entries that changed (dirtyAccountsOnly) and the validator fills
in the rest from its kept copy before anything reads them. The push still carried every entry, and at 384 books the
accounts are most of a payload. A push covers every state since the one before it (a state every step, a push every
round), so its delta is the union of those states' entries, each read from the push's own full accounts.

The service applies a delta only on top of the push it names as its base, in the same epoch (a random id drawn when
the validator starts), and says so: X-Accounts-Applied names the seq of a push it applied, and an answer of
{"accounts": "full_needed"} names one it could not. A service from before deltas sends neither and would read a delta
as the whole set, so a push is full until the service has applied one. A delta's base is the last push the service
applied: a delta it refused outright (a full queue's 503, or no answer) left it there, so the next push is a delta on
that same base carrying the refused one's entries too, where a full push would cost the most exactly when the service
is behind. A push is full again after a 200 that applied nothing (full_needed), after a full push that was not
applied, every RESYNC_EVERY pushes, after the validator asks the engine for every account, and after a state that
listed every account.

Pushes go out in order, each after the one before it has been answered (PushOrder): two pushes in flight at once could
reach the service out of order and break every chain after. A push whose turn comes after waiting, with MAX_WAITING
or more behind it, sends no accounts and hands its entries to the next, so a slow service sheds accounts, not trades.
"""
import asyncio
import secrets
import threading

RESYNC_EVERY = 60
MAX_WAITING = 2


def _key(k):
    """A key as the parsed state carries it: a digit string is an int (protocol normalize_int_keys)."""
    return int(k) if isinstance(k, str) and k.isdigit() else k


def chain_fields_wanted(lever_on: bool) -> bool:
    """Whether a push carries the chain's fields at all: only with the push_deltas lever named on; off, today's push."""
    return bool(lever_on)


class AccountsChain:
    """The push's account chain: the entries changed since the last push, the epoch and seq, and whether the next
    push is full or a delta. note_state, ask_full and take_keys are called from the state's thread; decide and record
    run in push order."""

    def __init__(self, epoch: str | None = None, resync_every: int = RESYNC_EVERY):
        self.epoch = epoch or secrets.token_hex(8)
        self.resync_every = max(1, int(resync_every))
        self._lock = threading.Lock()
        self._keys = set()
        self._carried = set()
        self._force_full = True
        self._confirmed = False
        self._last_applied = None
        self._seq = 0
        self._since_full = 0
        self._pending_seq = None
        self._pending_full = False
        self._pending_keys = set()
        self._pending_uids = None
        self._pending_reasons = {}
        self._carried_reasons = {}
        self._book_fees = {}
        self._applied_uids = None

    def note_state(self, raw_accounts, dirty_only: bool, book_fees=None) -> None:
        """A state's entries as the engine sent them, before the kept copy fills the rest: under dirtyAccountsOnly
        the ones it sent whole (their balances set) are the changed ones; an entry with its balances nil (an older
        engine's way of leaving one out) is not. Keys are read as the parsed state reads them (a digit string is an
        int). A state without dirtyAccountsOnly listed every account, and the next push is full."""
        with self._lock:
            if not dirty_only:
                self._force_full = True
            else:
                for uid, books in (raw_accounts or {}).items():
                    for book, entry in (books or {}).items():
                        if isinstance(entry, dict) and entry.get("bb") is not None:
                            self._keys.add((_key(uid), _key(book)))
            if book_fees:
                self._book_fees = book_fees

    def ask_full(self) -> None:
        """The validator asked the engine for every account: the next push is full."""
        with self._lock:
            self._force_full = True

    def take_keys(self) -> set:
        """The entries changed since the last push was built, handed to the push being built now."""
        with self._lock:
            keys, self._keys = self._keys, set()
            return keys

    def decide(self, keys, full_accounts, deregistered=(), drop: bool = False):
        """The push's chain fields and headers, at its turn: full, a delta, or (drop) no accounts at all."""
        with self._lock:
            if drop:
                self._carried |= set(keys)
                return {}, {"X-Accounts-Mode": "none"}
            keys = set(keys) | self._carried
            self._carried = set()
            seq = self._seq + 1
            self._seq = seq
            self._pending_seq = seq
            full = (self._force_full or not self._confirmed or self._last_applied is None
                    or self._since_full + 1 >= self.resync_every)
            uids = set(full_accounts or {})
            headers = {"X-Accounts-Epoch": self.epoch, "X-Accounts-Seq": str(seq)}
            fields = {"accounts_epoch": self.epoch, "accounts_seq": seq}
            self._pending_full = full
            self._pending_keys = keys
            self._pending_uids = uids
            self._pending_reasons = {}
            if full:
                self._force_full = False
                self._since_full = 0
                fields.update(accounts_mode="full", accounts=full_accounts)
                headers["X-Accounts-Mode"] = "full"
            else:
                self._since_full += 1
                delta = {}
                for uid, book in keys:
                    entry = (full_accounts.get(uid) or {}).get(book)
                    if entry is not None:
                        delta.setdefault(uid, {})[book] = entry
                dereg = set(deregistered)
                for u in sorted((self._applied_uids or set()) - uids):
                    went = "deregistered" if u in dereg else self._carried_reasons.get(u, "absent")
                    self._pending_reasons[u] = went
                removed = [{"uid": u, "reason": went} for u, went in self._pending_reasons.items()]
                base = self._last_applied
                fields.update(accounts_mode="delta", accounts=delta, accounts_base=base,
                              book_fees=self._book_fees, accounts_removed=removed)
                headers["X-Accounts-Mode"] = "delta"
                headers["X-Accounts-Base"] = str(base)
            return fields, {k: headers[k] for k in ("X-Accounts-Mode", "X-Accounts-Epoch", "X-Accounts-Seq",
                                                    "X-Accounts-Base") if k in headers}

    def record(self, status, headers, body) -> None:
        """The service's answer to the push just sent: applied only with a 200, no full_needed and its seq named.
        A delta refused outright (a non-200, or no answer) left the service on the last applied push, so its entries
        and the agents it named gone go to the next push, a delta on that same base. A 200 that applied nothing
        (full_needed, or no seq named) is the service's own word that a delta will not do, and a full push was full
        for a reason that still holds: either way the next push is full."""
        with self._lock:
            if self._pending_seq is None:
                return
            named = {str(k).lower(): v for k, v in (headers or {}).items()}.get("x-accounts-applied")
            applied = (status == 200 and (body or {}).get("accounts") != "full_needed"
                       and named == str(self._pending_seq))
            if applied:
                self._last_applied = self._pending_seq
                self._confirmed = True
                self._applied_uids = self._pending_uids
                self._carried_reasons = {}
            elif status == 200 or self._pending_full:
                self._force_full = True
            else:
                self._carried |= self._pending_keys
                self._carried_reasons.update(self._pending_reasons)
            self._pending_seq = None
            self._pending_keys = set()
            self._pending_reasons = {}


class PushOrder:
    """Pushes in the order they were built: turn(t) waits until every earlier ticket is done; it answers whether this
    push, having waited, should send no accounts because MAX_WAITING or more are queued behind it."""

    def __init__(self, max_waiting: int = MAX_WAITING):
        self.max_waiting = max(1, int(max_waiting))
        self._next = 1
        self._turn = 1
        self._events = {}

    def ticket(self) -> int:
        t = self._next
        self._next += 1
        return t

    async def turn(self, t: int) -> bool:
        waited = self._turn != t
        if waited:
            ev = self._events.setdefault(t, asyncio.Event())
            await ev.wait()
        self._events.pop(t, None)
        return waited and (self._next - 1 - t) >= self.max_waiting

    def done(self, t: int) -> None:
        """Called once per ticket, success or failure, so the push behind it is never held."""
        if t >= self._turn:
            self._turn = t + 1
        ev = self._events.get(self._turn)
        if ev is not None:
            ev.set()


async def push_in_order(chain, order, ticket, keys, payload, url, send, deregistered=()):
    """Send one push at its turn: the chain decides full, a delta or no accounts, the service's answer is recorded,
    and the turn passes to the next push whatever happens, so a failed send never holds the ones behind it."""
    drop = False
    try:
        drop = await order.turn(ticket)
        fields, headers = chain.decide(keys, payload.get("accounts") or {}, deregistered, drop=drop)
        if drop:
            payload.pop("accounts", None)
        else:
            payload.update(fields)
        answer = await send(payload, url, headers=headers)
        if not drop:
            chain.record(*(answer or (None, {}, {})))
    except Exception as exc:
        if not drop:
            chain.record(None, {}, {})
        import bittensor as bt
        bt.logging.warning(f"push_in_order: the push failed: {type(exc).__name__}: {exc!r}")
    finally:
        order.done(ticket)
