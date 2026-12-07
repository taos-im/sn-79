# SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
# SPDX-License-Identifier: MIT
"""
Random market-maker agent: places limit orders at random prices between the
best bid and ask. Supports GenTRX distributed training via agent params.

On the exchange a book with no resting orders shows no levels; its price is the subnet's
pool, and the agent quotes around that at `spread`. Optional parameters, each off by default:
  books              a count (the first so many book ids), ids ("3,5,8"), or unset for every book
  max_open_per_side  the most resting orders the agent keeps on each side of a book (0: no cap)
  min_quote_size, max_quote_size
                     size an order in quote (TAO) instead of base, so one setting suits books
                     whose prices differ a hundredfold
"""
import bittensor as bt
from taos.common.agents import launch
from taos.im.agents import GenTRXAgent, parse_history_books
from taos.im.protocol.models import OrderDirection, STP, TimeInForce, LoanSettlementOption
import random

class RandomMakerAgent(GenTRXAgent):
    """Example: rests random passive quotes, useful as background liquidity."""
    def initialize(self):
        """
        Initializes properties, variables and quantities that will be used by the agent.
        The fields attached to `self.config` are defined in the launch parameters.
        """
        super().initialize()
        self.min_quantity  = self.config.min_quantity
        self.max_quantity  = self.config.max_quantity
        self.min_leverage  = self.config.min_leverage if hasattr(self.config, 'min_leverage') else 0.0
        self.max_leverage  = self.config.max_leverage if hasattr(self.config, 'max_leverage') else 0.0
        self.max_fee_rate  = self.config.max_fee_rate if hasattr(self.config, 'max_fee_rate') else 0.005
        self.expiry_period = self.config.expiry_period
        self.spread        = getattr(self.config, 'spread', 0.01)
        self.delegate      = getattr(self.config, 'delegate', '')
        self.open_orders   = {}
        self.books             = parse_history_books(getattr(self.config, 'books', None))
        self.max_open_per_side = int(getattr(self.config, 'max_open_per_side', 0) or 0)
        self.min_quote_size    = float(getattr(self.config, 'min_quote_size', 0.0) or 0.0)
        self.max_quote_size    = float(getattr(self.config, 'max_quote_size', 0.0) or 0.0)

    def quantity(self, price=None):
        """
        Obtains a random quantity for order placement within the bounds defined by the agent strategy parameters:
        in base, or, when a quote size is set and the price is known, the base that the drawn quote buys.
        """
        volume_decimals = getattr(self.simulation_config, 'volumeDecimals', 8)
        if self.max_quote_size > 0 and price:
            return round(random.uniform(self.min_quote_size, self.max_quote_size) / price, volume_decimals)
        return round(random.uniform(self.min_quantity, self.max_quantity), volume_decimals)

    def book_ids(self, books):
        """The ids this agent quotes, read from the keys alone: a lazy state builds a book only when it is read."""
        ids = sorted(books.keys(), key=int)
        if isinstance(self.books, set):
            return [b for b in ids if int(b) in self.books]
        if isinstance(self.books, int):
            return ids[:self.books]
        return ids

    def open_count(self, book_id, side):
        """The agent's own resting orders on one side of a book."""
        return sum(1 for order in (self.accounts[book_id].orders or []) if order.side == side)

    def leverage(self, response):
        """
        Obtains a random leverage value for order placement within the bounds defined by the agent strategy parameters.
        """
        # EXCHANGE MODE RUNS WITH maxLeverage=0, so a leveraged order is REFUSED at placement rather
        # than executed unleveraged. Returning 0 here rather than at each call site also fixes the
        # `quantity() * (1 + leverage())` sizing below, which would otherwise inflate an order the
        # exchange will not accept. Simulation behaviour is unchanged.
        # TAKEN FROM THE RESPONSE, NOT FROM THE AGENT. One agent instance serves both
        # validators concurrently, so a flag on the AGENT describes whichever request last
        # ran update(): it reads as "this agent is in exchange mode", which is not a thing an
        # agent can be. The mechanism is a property of the response being built, so the
        # decision is taken from the response passed in.
        if response.exchange_mode:
            return 0.0
        return round(random.uniform(self.min_leverage, self.max_leverage), 2)

    def respond_simulation(self, state):
        """Simulation-mode branch of this agent's per-step response; the strategy itself is shared."""
        price_decimals  = getattr(self.simulation_config, 'priceDecimals',  8)
        volume_decimals = getattr(self.simulation_config, 'volumeDecimals', 8)
        tif           = TimeInForce.GTT
        expiry_period = self.expiry_period
        # Initialize a response class associated with the current miner
        response = self.make_response()
        exchange = bool(getattr(response, 'exchange_mode', False))
        pools = getattr(self, '_pools', None) or {}
        # Iterate over the book realizations in the state message that this agent quotes
        books = state.books or {}
        for book_id in self.book_ids(books):
            if exchange and int(book_id) == 0:
                continue   # the root network has no pool to make a market against
            book = books[book_id]
            bids = book.bids if hasattr(book, 'bids') else []
            asks = book.asks if hasattr(book, 'asks') else []
            pool_price = float((pools.get(int(book_id)) or {}).get('price', 0) or 0) if exchange else 0.0
            if bids and asks:
                bid, ask = bids[0].price, asks[0].price
            elif pool_price > 0:
                # On the exchange a side without resting orders is priced by the pool, so quote around it
                bid = ask = pool_price
            elif bids:
                bid = ask = bids[0].price
            elif asks:
                bid = ask = asks[0].price
            else:
                continue
            if book_id not in self.accounts:
                bt.logging.warning(f"No account data for book {book_id} — skipping")
                continue

            # NEW: Maker and taker fees will be dynamically moving under the DIS fee policy
            # The below demonstrates a simple approach for reacting to the changing rates in trading logic
            previous_maker_rate = self.accounts[book_id].fees.maker_fee_rate
            # Positive rate implies a fee is to be paid, negative rate results in rebates to the trader
            # Check the rate against the configured tolerance
            if previous_maker_rate > self.max_fee_rate:
                # If the rate exceeds the tolerance, cancel the order closest to the best level,
                bidOrders = {order.price : order for order in self.accounts[book_id].orders if order.side == OrderDirection.BUY}
                if bidOrders:
                    topBid = max(bidOrders.keys())
                    response.cancel_order(book_id, bidOrders[topBid].id)
                askOrders = {order.price : order for order in self.accounts[book_id].orders if order.side == OrderDirection.SELL}
                if askOrders:
                    topAsk = min(askOrders.keys())
                    response.cancel_order(book_id, askOrders[topAsk].id)
                continue

            # When bid == ask (empty book or AMM pool price), place orders at a
            # fixed spread around the price rather than between the levels.
            if bid == ask:
                bidprice = round(bid * (1 - self.spread), price_decimals)
                askprice = round(ask * (1 + self.spread), price_decimals)
            else:
                # Calculate placement prices for new orders to be a random distance between the current best bid and best ask
                bidprice = round(random.uniform(bid, ask), price_decimals)
                askprice = round(random.uniform(bidprice, ask), price_decimals)

            # If the bid and ask prices are different i.e the spread is not too small to place both orders at different prices
            if bidprice != askprice:
                bt.logging.info(f"BOOK {book_id} | QUOTE : {self.accounts[book_id].quote_balance.total} [LOAN {self.accounts[book_id].quote_loan} | COLLAT {self.accounts[book_id].quote_collateral}]")
                bt.logging.info(f"BOOK {book_id} | BASE : {self.accounts[book_id].base_balance.total} [LOAN {self.accounts[book_id].base_loan} | COLLAT {self.accounts[book_id].base_collateral}]")
                # BUY side
                # Obtain a random leverage value if there is no open margin position on sell side
                leverage   = self.leverage(response) if self.accounts[book_id].base_loan == 0 else 0.0
                # If an open opposite margin position exists, repay the corresponding loans in order
                # from oldest to newest by setting LoanSettlementOption.FIFO
                settlement = LoanSettlementOption.NONE if self.accounts[book_id].base_loan == 0 else LoanSettlementOption.FIFO
                # If placing unleveraged order, increase the quantity to better match the average total size of
                # leveraged orders on the other side.  This avoids accumulating too much inventory in one currency.
                quantity   = round(max(self.quantity(bidprice) * (1 + self.leverage(response)), self.min_order_size(book_id)), volume_decimals)   # at least the book's own floor
                # If the side already holds as many resting orders as the cap allows, leave it until one fills or expires
                if self.max_open_per_side and self.open_count(book_id, OrderDirection.BUY) >= self.max_open_per_side:
                    pass
                # If the agent can afford to place the buy order
                elif self.accounts[book_id].quote_balance.free >= quantity * bidprice:
                    response.limit_order(
                        book_id=book_id,
                        direction=OrderDirection.BUY,
                        quantity=quantity,
                        price=bidprice,
                        stp=STP.CANCEL_BOTH,
                        timeInForce=tif,
                        expiryPeriod=expiry_period,
                        leverage=leverage,
                        settlement_option=settlement
                    )
                    bt.logging.info(f"SUBMITTING BUY LIMIT ORDER FOR {str(round(1+leverage,2))+'x' if leverage > 0 else ''}{quantity}@{bidprice}")
                else:
                    bt.logging.error(f"CANNOT SUBMIT BUY ORDER FOR {str(round(1+leverage,2))+'x' if leverage > 0 else ''}{quantity}@{bidprice} : Insufficient quote balance!")
                # SELL side
                # Obtain a random leverage value if there is no open margin position on buy side
                leverage   = self.leverage(response) if self.accounts[book_id].quote_loan == 0 else 0.0
                # If an open opposite margin position exists, repay the corresponding loans in order
                # from oldest to newest by setting LoanSettlementOption.FIFO
                settlement = LoanSettlementOption.NONE if self.accounts[book_id].quote_loan == 0 else LoanSettlementOption.FIFO
                # If placing unleveraged order, increase the quantity to better match the average total size of
                # leveraged orders on the other side.  This avoids accumulating too much inventory in one currency.
                quantity   = round(max(self.quantity(askprice) * (1 + self.leverage(response)), self.min_order_size(book_id)), volume_decimals)   # at least the book's own floor
                # If the side already holds as many resting orders as the cap allows, leave it until one fills or expires
                if self.max_open_per_side and self.open_count(book_id, OrderDirection.SELL) >= self.max_open_per_side:
                    pass
                # If the agent can afford to place the sell order
                elif self.accounts[book_id].base_balance.free >= quantity:
                    response.limit_order(
                        book_id=book_id,
                        direction=OrderDirection.SELL,
                        quantity=quantity,
                        price=askprice,
                        stp=STP.CANCEL_NEWEST,
                        timeInForce=tif,
                        expiryPeriod=expiry_period,
                        leverage=leverage,
                        settlement_option=settlement
                    )
                    bt.logging.info(f"SUBMITTING SELL LIMIT ORDER FOR {str(round(1+leverage,2))+'x' if leverage > 0 else ''}{quantity}@{askprice}")
                else:
                    bt.logging.error(f"CANNOT SUBMIT SELL ORDER FOR {str(round(1+leverage,2))+'x' if leverage > 0 else ''}{quantity}@{askprice} : Insufficient base balance!")
        # Return the response with instructions appended
        # The response will be serialized and sent back to the validator for processing
        return response

if __name__ == "__main__":
    """
    Example command for local standalone testing execution using Proxy:
    python RandomMakerAgent.py --port 8888 --agent_id 0 --params min_quantity=0.25 max_quantity=1.0 min_leverage=0.0 max_leverage=1.0 expiry_period=200000000000 max_fee_rate=0.002

    NOTE min_quantity: the engine refuses a BASE-currency order whose volume is under
    the exchange's `minOrderSize` -- 0.25 alpha in simulation_0.xml -- BEFORE it looks at
    direction, so a smaller draw is rejected outright with MINIMUM_ORDER_SIZE_VIOLATION
    and never reaches the book. 0.1 put the bottom of the sampling range below that floor,
    so a fraction of orders failed for a reason nothing in the log explains. Check the
    floor for your config: the exchange logs it at startup as
    "Exchange order floors: minOrderSize=<N> alpha".
    """
    launch(RandomMakerAgent)
