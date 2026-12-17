"""A queued order's receipt is the data service's signature over the order's identity and the time it received it.

The service's text is eight lines joined by a newline, UTF-8, no trailing newline, integers in decimal and strings
exactly as queued; the signature is sr25519 over the raw bytes, by a key the service publishes at
GET /api/v1/meta/receipt-key (the current key, and the previous one during a rotation). An order without a receipt is
unsigned, one naming a key the validator does not hold is unknown, and one whose text does not match its signature is
refused.
"""

from bittensor_wallet import Keypair

from taos.im.validator import receipts

SERVICE = Keypair.create_from_seed("0x" + "11" * 32)
PREVIOUS = Keypair.create_from_seed("0x" + "22" * 32)


def _route(*pairs):
    return {
        "keys": [
            {"id": kp.ss58_address, "public_key": "0x" + kp.public_key.hex(), "current": current}
            for kp, current in pairs
        ]
    }


def _signed(order, kp=SERVICE):
    order = dict(order, receiptKeyId=kp.ss58_address)
    text = receipts.order_receipt_text(order).encode("utf-8")
    return dict(order, receiptSig="0x" + kp.sign(text).hex())


ORDER = {
    "agentId": 7,
    "_order_id": "5c1e0b9a-17",
    "_meta": {"signature": "0xabc", "batch_index": 2},
    "receivedNs": 1_700_000_000_123_456_789,
    "deadlineNs": 1_700_000_060_123_456_789,
    "type": "PLACE_ORDER_LIMIT",
}


def test_the_text_is_the_services_eight_lines():
    text = receipts.receipt_text("5Key", 7, "5c1e0b9a-17", "0xabc", 2, 1700, 1800)
    assert text == (
        "MVTRX receipt\nkey: 5Key\nagent: 7\norder: 5c1e0b9a-17\n"
        "signature: 0xabc\nindex: 2\nreceived: 1700\ndeadline: 1800"
    )


def test_a_missing_order_id_or_signature_is_empty_and_a_missing_index_is_zero():
    order = {"agentId": 7, "receiptKeyId": "5Key", "receivedNs": 1700, "deadlineNs": 1800}
    assert receipts.order_receipt_text(order) == (
        "MVTRX receipt\nkey: 5Key\nagent: 7\norder: \nsignature: \nindex: 0\nreceived: 1700\ndeadline: 1800"
    )


def test_an_order_signed_by_the_current_or_the_previous_key_is_admitted():
    keys = receipts.parse_keys(_route((SERVICE, True), (PREVIOUS, False)))
    assert receipts.verify(_signed(ORDER), keys) == receipts.SIGNED
    assert receipts.verify(_signed(ORDER, PREVIOUS), keys) == receipts.SIGNED


def test_an_order_changed_after_its_receipt_is_refused():
    keys = receipts.parse_keys(_route((SERVICE, True)))
    signed = _signed(ORDER)
    for changed in (
        dict(signed, agentId=8),
        dict(signed, receivedNs=signed["receivedNs"] + 1),
        dict(signed, _meta={"signature": "0xabc", "batch_index": 3}),
        dict(signed, _order_id="another"),
    ):
        assert receipts.verify(changed, keys) == receipts.BAD_SIGNATURE


def test_an_unsigned_order_an_unknown_key_and_a_malformed_stamp_are_named():
    keys = receipts.parse_keys(_route((SERVICE, True)))
    assert receipts.verify(ORDER, keys) == receipts.UNSIGNED
    assert receipts.verify(_signed(ORDER, PREVIOUS), keys) == receipts.UNKNOWN_KEY
    assert receipts.verify(dict(_signed(ORDER), receiptSig="0x1234"), keys) == receipts.MALFORMED
    assert receipts.verify(dict(_signed(ORDER), receiptSig=None), keys) == receipts.MALFORMED
    assert receipts.verify(dict(_signed(ORDER), receivedNs=None), keys) == receipts.MALFORMED


def test_the_route_gives_only_keys_whose_public_key_is_their_id():
    good = _route((SERVICE, True))["keys"][0]
    forged = dict(good, id=PREVIOUS.ss58_address)
    keys = receipts.parse_keys({"keys": [good, forged, {"id": "x", "public_key": "0xnot-hex"}]})
    assert list(keys) == [SERVICE.ss58_address]
    assert receipts.parse_keys({"keys": []}) == {}
    assert receipts.parse_keys(None) == {}


class _Resp:
    def __init__(self, status, body):
        self.status, self.body = status, body

    async def json(self):
        return self.body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


class _Session:
    def __init__(self, *answers):
        self.answers, self.urls = list(answers), []

    def get(self, url, **kw):
        self.urls.append(url)
        return _Resp(200, self.answers.pop(0) if len(self.answers) > 1 else self.answers[0])


def _run(coro):
    import asyncio

    return asyncio.run(coro)


def test_the_check_reads_the_keys_once_and_again_only_for_an_unknown_key():
    check = receipts.ReceiptCheck(enforce=False, refresh_s=60.0)
    session = _Session(_route((SERVICE, True)), _route((PREVIOUS, True), (SERVICE, False)))
    _run(check.ensure_keys(session, "http://svc", [_signed(ORDER)], now=100.0))
    _run(check.ensure_keys(session, "http://svc", [_signed(ORDER)], now=101.0))
    assert session.urls == ["http://svc/api/v1/meta/receipt-key"]
    _run(check.ensure_keys(session, "http://svc", [_signed(ORDER, PREVIOUS)], now=160.0))
    assert len(session.urls) == 2 and PREVIOUS.ss58_address in check.keys
    _run(check.ensure_keys(session, "http://svc", [dict(_signed(ORDER), receiptKeyId="5Unknown")], now=161.0))
    assert len(session.urls) == 2, "an unknown key reads the route again at most once per refresh_s"


def test_off_it_counts_every_verdict_and_refuses_nothing_on_it_refuses_all_but_signed():
    keys = _route((SERVICE, True))
    for enforce, refused in ((False, []), (True, ["receipt unsigned", "receipt bad_signature"])):
        check = receipts.ReceiptCheck(enforce=enforce)
        _run(check.ensure_keys(_Session(keys), "http://svc", [], now=0.0))
        got = [check.admit(o) for o in (_signed(ORDER), ORDER, dict(_signed(ORDER), agentId=9))]
        assert [g for g in got if g] == refused
        assert check.counts == {"signed": 1, "unsigned": 1, "bad_signature": 1}


def test_the_services_own_receipts_verify_and_their_text_is_rebuilt():
    """The vector is the data service's own output (a test seed): its route's answer and queued orders with the text
    it signed and the signature. sr25519 signatures are randomised, so they are checked by verifying them."""
    import json
    from pathlib import Path

    vector = json.loads((Path(__file__).parent / "fixtures" / "receipt_vector.json").read_text())
    keys = receipts.parse_keys(vector["receipt_key"])
    assert len(keys) == 1
    for case in vector["orders"]:
        order = case["queued"]
        assert receipts.order_receipt_text(order) == case["text"]
        assert receipts.verify(order, keys) == receipts.SIGNED
        assert receipts.verify(dict(order, agentId=order["agentId"] + 1), keys) == receipts.BAD_SIGNATURE
