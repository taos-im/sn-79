# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""drand quicknet's signature verifies in pure Python, without the chainlayer.

The chainlayer's verifier (drand_verify) checks a quicknet beacon's BLS signature against the chain key; a validator
without the chainlayer used the beacon unverified. drand_verify.py is the same check on py_ecc: quicknet's published
round 1 verifies, another round against the same signature does not, a flipped byte does not or is not a point,
malformed input is a ValueError, and a round's answer is cached.
"""
import pytest

py_ecc = pytest.importorskip("py_ecc")
from taos.im.validator import drand_verify as dv  # noqa: E402

# quicknet round 1, as https://api.drand.sh/<chain>/public/1 serves it (the chainlayer's own fixture)
ROUND_1_SIG = "b55e7cb2d5c613ee0b2e28d6750aabbb78c39dcc96bd9d38c2c2e12198df95571de8e8e402a0cc48871c7089a2b3af4b"


def test_the_published_round_1_verifies():
    assert dv.verify_quicknet_beacon(1, ROUND_1_SIG) is True


def test_another_round_does_not_verify_against_the_same_signature():
    assert dv.verify_quicknet_beacon(2, ROUND_1_SIG) is False


def test_a_flipped_byte_does_not_verify_or_is_not_a_point():
    sig = bytearray(bytes.fromhex(ROUND_1_SIG))
    sig[10] ^= 0x01
    try:
        assert dv.verify_quicknet_beacon(1, bytes(sig).hex()) is False
    except ValueError:
        pass


def test_malformed_inputs_are_errors_not_panics():
    with pytest.raises(ValueError):
        dv.verify_quicknet_beacon(1, "zz")
    with pytest.raises(ValueError):
        dv.verify_quicknet_beacon(1, "00" * 10)


def test_a_rounds_answer_is_cached_and_the_verifier_is_marked_slow():
    dv.verify_quicknet_beacon.cache_clear()
    dv.verify_quicknet_beacon(1, "0x" + ROUND_1_SIG)
    before = dv.verify_quicknet_beacon.cache_info().hits
    dv.verify_quicknet_beacon(1, "0x" + ROUND_1_SIG)
    assert dv.verify_quicknet_beacon.cache_info().hits == before + 1
    assert dv.verify_quicknet_beacon.slow is True
