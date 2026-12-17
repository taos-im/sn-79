# SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""The binary wire to miners: a state update and its reply as msgpack bodies (validator option --neuron.query_binary).

On the JSON route a request is a synapse whose `compressed` field holds base64 text of two compressed msgpack frames,
the books (one blob, the same for every miner) and the miner's own payload (its accounts and notices, the config, an
empty response), and the reply is a synapse whose `compressed` field holds base64 text of the compressed response. On
this wire the same two frames travel as they are, in one msgpack body (Request) posted to ROUTE on the miner's axon
with the JSON route's headers, so bittensor's middleware checks blacklist, signature, nonce and priority from the
headers as it does for the JSON route, before the body is read. The reply body is the compressed {"response": ...} map,
compressed with the request's engine. The validator sends the frames of the miner's JSON request (request_of), so a
miner reads the same state from either route. A payload may also carry the miner's volume sums by book beside its
accounts ("volumes"), which read_request writes into the accounts as the JSON route's payload carries them.

A miner that serves ROUTE says so in its replies (AgentResponse.wire = VERSION). A validator with the binary wire on
sends it binary requests from the next round, and JSON to every miner that has not said so; a binary request answered
404 (a miner back on a release without the route) is sent again as JSON in the same round, and that miner gets JSON
until it says so again. The signature covers the same fields on both routes (the state synapse hashes no body field),
so the binary body is exactly as authenticated as the JSON one.
"""
import time

import msgspec
import pybase64

from taos.im.utils.compress import bounded_decompress, compressors

ROUTE = "MarketSimulationStateUpdateMsgpack"
CONTENT_TYPE = "application/msgpack"
VERSION = 1
MAX_FRAME_BYTES = 256 * 1024 * 1024  # one request frame decompressed, as a miner reads it
REPLY_LEVEL = -1  # the JSON route's reply level (MarketSimulationStateUpdate.compress)
MSGPACK_FROM = 45  # the protocol version from which the frames are msgpack (taos.im.utils.compress.compress)


class Request(msgspec.Struct, frozen=True):
    """A binary request's body: the synapse fields a miner reads, and the two compressed frames."""
    timestamp: int
    version: int | None
    engine: str
    books: bytes
    payload: bytes


_encoder = msgspec.msgpack.Encoder()
_request = msgspec.msgpack.Decoder(Request)


def request_body(timestamp: int, version: int | None, engine: str, books: bytes, payload: bytes) -> bytes:
    """One miner's request body from the round's books frame and that miner's payload frame."""
    return _encoder.encode(Request(timestamp, version, engine, books, payload))


def request_of(synapse, books: bytes | None = None) -> bytes | None:
    """The binary request body carrying the frames of a JSON request synapse (its compressed {"books", "payload"}
    base64 text), or None when the synapse does not carry msgpack frames that way. books: the books frame already
    decoded from that text, which is the same for every miner of a round."""
    compressed = getattr(synapse, "compressed", None)
    if not isinstance(compressed, dict) or synapse.version is None or synapse.version < MSGPACK_FROM:
        return None
    text, payload = compressed.get("books"), compressed.get("payload")
    if not isinstance(text, str) or not isinstance(payload, str):
        return None
    if books is None:
        books = pybase64.b64decode(text)
    return request_body(synapse.timestamp, synapse.version, synapse.compression_engine, books,
                        pybase64.b64decode(payload))


_raw_books = msgspec.msgpack.Decoder(dict[int, msgspec.Raw] | None)


def with_volumes(payload: dict) -> dict:
    """A binary payload as the JSON route's: a payload that carries the miner's volume sums by book beside its accounts
    ("volumes") has each account's volume `v` written in here, as the JSON route's payload carries it (0.0 on a book
    with none). A payload without them is returned as it is."""
    volumes = payload.pop("volumes", None)
    if volumes is not None:
        for accounts in (payload.get("accounts") or {}).values():
            for book_id, account in accounts.items():
                account["v"] = volumes.get(book_id, 0.0)
    return payload


def read_request(body: bytes, max_bytes: int = MAX_FRAME_BYTES, raw_books: bool = False) -> tuple[Request, dict]:
    """A binary request's fields and its state, decoded as the JSON route's decompress() decodes it:
    {"books": ..., **payload}. Each frame is decompressed under max_bytes. raw_books: each book is left as its msgpack,
    for a lazy read that decodes a book when the agent first reads it (LazyBooks)."""
    request = _request.decode(body)
    books = bounded_decompress(request.books, request.engine, max_bytes)
    books = _raw_books.decode(books) if raw_books else msgspec.msgpack.decode(books)
    payload = with_volumes(msgspec.msgpack.decode(bounded_decompress(request.payload, request.engine, max_bytes)))
    return request, {"books": books, **payload}


def reply_body(response, engine: str, level: int = REPLY_LEVEL) -> bytes:
    """A reply's body: the compressed {"response": ...} map the JSON route carries in base64."""
    data = response.model_dump(mode="json") if response is not None else None
    return compressors[engine](_encoder.encode({"response": data}), level)


def serve(axon, handle, blacklist_fn=None, priority_fn=None, verify_fn=None, lazy=False):
    """Serve ROUTE on a bittensor axon.

    bittensor's middleware reads the headers into a synapse and runs blacklist, verify (signature and nonce) and
    priority on it, as for the JSON route; then this endpoint reads the body into the synapse the JSON route's forward
    has after decompress(lazy) (lazy: a bool, or a callable read per request), and handle(synapse), sync or async,
    returns the agent's response. Read lazily, a book stays msgpack until the agent first reads it, so an agent pays
    for the books it reads. Errors answer as bittensor's do: a JSON {"message": ...} with the status code."""
    from starlette.requests import Request as HttpRequest
    from starlette.responses import JSONResponse, Response
    from taos.im.protocol import MarketSimulationStateUpdate

    axon.forward_class_types[ROUTE] = MarketSimulationStateUpdate
    axon.blacklist_fns[ROUTE] = blacklist_fn
    axon.priority_fns[ROUTE] = priority_fn
    axon.verify_fns[ROUTE] = verify_fn or axon.default_verify
    axon.forward_fns[ROUTE] = handle

    def status(code: int, message: str, start: float) -> dict:
        return {"bt_header_axon_status_code": str(code), "bt_header_axon_status_message": message,
                "bt_header_axon_process_time": str(time.time() - start)}

    async def endpoint(request: HttpRequest) -> Response:
        start = time.time()
        lazily = lazy() if callable(lazy) else lazy
        try:
            synapse = MarketSimulationStateUpdate.from_headers(request.headers)
            fields, state = read_request(await request.body(), raw_books=lazily)
            synapse.timestamp = fields.timestamp
            synapse.version = fields.version
            synapse.compression_engine = fields.engine
            synapse.populate(state, lazy=lazily)
        except Exception as ex:
            message = f"Request does not decode: {str(ex)[:200]}"
            return JSONResponse({"message": message}, status_code=400, headers=status(400, message, start))
        try:
            response = handle(synapse)
            if hasattr(response, "__await__"):
                response = await response
            if response is not None:
                response.wire = VERSION
            body = reply_body(response, fields.engine)
        except Exception as ex:
            message = f"Internal Server Error: {type(ex).__name__}"
            return JSONResponse({"message": message}, status_code=500, headers=status(500, message, start))
        return Response(content=body, media_type=CONTENT_TYPE, headers=status(200, "Success", start))

    axon.router.add_api_route(f"/{ROUTE}", endpoint, methods=["POST"])
    axon.app.include_router(axon.router)
    return axon
