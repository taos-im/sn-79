# SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT


def add_simulation_args(cls, parser):
    """Add simulation engine arguments to the parser. Only called when --engine simulation."""

    parser.add_argument(
        "--simulation.seeding.fundamental.symbol.coinbase",
        type=str,
        help="Ignored, kept so a launcher that still passes it starts: the seed service no longer subscribes to "
             "the fundamental's Coinbase symbol (its step seed is a drand round the validator sends).",
        default="BTC-USD",
    )

    parser.add_argument(
        "--simulation.seeding.fundamental.symbol.binance",
        type=str,
        help="Ignored, kept so a launcher that still passes it starts: the seed service no longer subscribes to "
             "the fundamental's Binance symbol (its step seed is a drand round the validator sends).",
        default="btcusdt",
    )

    from taos.im.config import _flag
    parser.add_argument(
        "--simulation.seeding.drand",
        type=_flag,
        nargs="?",
        const=True,
        default=True,
        help="Take the fundamental's step seed from a drand quicknet round (default on). Off ('false'): no drand "
             "endpoint is asked; the chain's Drand pulse is taken where there is a chain, else 32 random bytes go "
             "as round 0 at once.",
    )

    parser.add_argument(
        "--simulation.seeding.early_steps",
        type=int,
        default=2,
        help="Draw the fundamental's step seed this many states ahead of the state whose reply window crosses its "
             "boundary, in the background, and send it with every batch from then to that state, which waits for it "
             "only if the draw is late. The default, 2, starts the draw about two rounds before that state. 0 draws "
             "it at that state, which waits for drand. Kept below the shortest seed interval's steps.",
    )

    parser.add_argument(
        "--simulation.seeding.external.symbol.coinbase",
        type=str,
        help="Coinbase futures market symbol price to be used to seed external price used in simulation.",
        default="TAO-PERP-INTX",
    )

    parser.add_argument(
        "--simulation.seeding.external.symbol.binance",
        type=str,
        help="Binance futures market symbol price to be used to seed external price used in simulation.",
        default="taousdt",
    )

    parser.add_argument(
        "--simulation.seeding.external.sampling_seconds",
        type=int,
        help="Real time period in seconds over which external trade prices are written to file.",
        default=60,
    )

    parser.add_argument(
        "--simulation.xml_config",
        type=str,
        help="Path to XML file containing simulation configuration.",
        default="../../../simulate/trading/run/config/multiasset_simulation_0.xml",
    )

    parser.add_argument(
        "--simulation.data_service_url",
        type=str,
        help="Base URL of the MVTRX Data Service, used to fetch wallet-submitted orders "
             "each simulation tick (GET /api/v1/orders/pending). "
             "Set to empty string to disable external order fetching.",
        default="http://localhost:8080",
    )

    parser.add_argument(
        "--simulation.receipt_enforce",
        action="store_true",
        help="Refuse a queued order whose data-service receipt does not verify under a key the service publishes at "
             "GET /api/v1/meta/receipt-key (unsigned, an unknown key, a bad signature or a malformed stamp). Off by "
             "default: every verdict is still counted (the queued_orders_receipt_* gauges), so a rollout is watched "
             "before it binds.",
        default=False,
    )

    parser.add_argument(
        "--simulation.network",
        type=str,
        help="Network identifier declared in ingest payloads to the data service (e.g. 'local', 'testnet', "
             "'mainnet'), so the service can refuse payloads meant for another network. Unset: none is declared.",
        default=None,
    )
