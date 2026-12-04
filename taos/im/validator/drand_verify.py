# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""drand quicknet beacon verification in pure Python, for a validator without the chainlayer (the fundamental
seed's fallback).

The fundamental seed takes a quicknet round when two operators' endpoints serve the same randomness, checked to be
the sha256 of the beacon's signature; where the chainlayer is installed its verifier checks the BLS signature itself
against drand's chain key, and where it is not the round was counted drand_unverified. This module is that check
without the chainlayer: quicknet's scheme is bls-unchained-g1-rfc9380, a 48-byte G1 signature on
sha256(round as 8 big-endian bytes) under a 96-byte G2 chain key, hashed to G1 by RFC 9380's
BLS12381G1_XMD:SHA-256_SSWU_RO with the NUL (basic) domain separation tag, so a beacon verifies when
e(signature, g2) equals e(H(message), key). py_ecc does the curve arithmetic in pure Python, so one verification
takes seconds, not milliseconds: the caller runs it off the event loop (VERIFY_SLOW), and a round's answer is cached
so two endpoints serving the same beacon cost one check.
"""
import functools
import hashlib

from py_ecc.bls.hash_to_curve import hash_to_G1
from py_ecc.bls.point_compression import decompress_G1, decompress_G2
from py_ecc.optimized_bls12_381 import FQ12, G2, curve_order, final_exponentiate, is_inf, multiply, neg, pairing

# quicknet, as drand's /info publishes it
QUICKNET_CHAIN_HASH = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
QUICKNET_PUBLIC_KEY_HEX = (
    "83cf0f2896adee7eb8b5f01fcad3912212c437e0073e911fb90022d3e760183c8c4b450b6a0a6c3ac6a5776a2d10"
    "64510d1fec758c921cc22b0e17e63aaf4bcb5ed66304de9cf809bd274ca73bab4af5a6e9c76a4bc09e76eae8991ef5ece45a"
)
DST = b"BLS_SIG_BLS12381G1_XMD:SHA-256_SSWU_RO_NUL_"
VERIFY_SLOW = True   # seconds a check, in pure Python: run it off the event loop
_CACHE = 64


def _message(round_: int) -> bytes:
    """Unchained quicknet signs the sha256 of the round number alone (the previous signature is empty)."""
    return hashlib.sha256(int(round_).to_bytes(8, "big")).digest()


@functools.lru_cache(maxsize=1)
def _chain_key():
    raw = bytes.fromhex(QUICKNET_PUBLIC_KEY_HEX)
    if len(raw) != 96:
        raise ValueError("quicknet key: not 96 bytes")
    z1, z2 = int.from_bytes(raw[:48], "big"), int.from_bytes(raw[48:], "big")
    return decompress_G2((z1, z2))


def _signature_point(signature_hex: str):
    """The signature as a G1 point in the prime-order subgroup; ValueError when it is not one."""
    raw = bytes.fromhex(str(signature_hex).strip().removeprefix("0x"))
    if len(raw) != 48:
        raise ValueError(f"quicknet signature: {len(raw)} bytes, not 48")
    point = decompress_G1(int.from_bytes(raw, "big"))
    if not is_inf(multiply(point, curve_order)):
        raise ValueError("quicknet signature: not in the subgroup")
    return point


@functools.lru_cache(maxsize=_CACHE)
def verify_quicknet_beacon(round_: int, signature_hex: str) -> bool:
    """Whether `signature_hex` (48 bytes, compressed G1) is quicknet's signature on `round_`. ValueError when the
    signature cannot be read as a point; a well-formed signature that is not the round's is False."""
    signature = _signature_point(signature_hex)
    hashed = hash_to_G1(_message(round_), DST, hashlib.sha256)
    # e(signature, g2) == e(H, key)  <=>  e(signature, g2) * e(H, -key) == 1, one final exponentiation
    product = pairing(G2, signature, final_exponentiate=False) * pairing(neg(_chain_key()), hashed,
                                                                           final_exponentiate=False)
    return final_exponentiate(product) == FQ12.one()


verify_quicknet_beacon.slow = VERIFY_SLOW
