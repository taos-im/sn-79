/*
 * SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <deque>
#include <unordered_map>
#include <stdexcept>

#include <fmt/format.h>
#include "CSVPrintable.hpp"
#include "IHumanPrintable.hpp"

#include <taosim/book/BookSignals.hpp>
#include <taosim/book/OrderContainer.hpp>
#include <taosim/book/TickContainer.hpp>
#include "common.hpp"

//-------------------------------------------------------------------------

class Simulation;

//-------------------------------------------------------------------------

namespace taosim::book
{

//-------------------------------------------------------------------------

class Book : public CSVPrintable, public JsonSerializable
{
public:
    using Ptr = std::shared_ptr<Book>;
    using OptLevelRef = std::optional<std::reference_wrapper<TickContainer>>;
    using OptConstLevelRef = std::optional<std::reference_wrapper<const TickContainer>>;

    Book(
        Simulation* simulation,
        BookId id,
        size_t maxDepth,
        size_t detailedDepth,
        std::shared_ptr<OrderID> orderIdCounter = {},
        std::shared_ptr<TradeID> tradeIdCounter = {});

    [[nodiscard]] BookId id() const noexcept { return m_id; }
    [[nodiscard]] size_t maxDepth() const noexcept { return m_maxDepth; }
    [[nodiscard]] size_t detailedDepth() const noexcept { return m_detailedDepth; }
    [[nodiscard]] BookSignals& signals() noexcept { return m_signals; }
    [[nodiscard]] auto&& buyQueue(this auto&& self) noexcept { return self.m_buyQueue; }
    [[nodiscard]] auto&& sellQueue(this auto&& self) noexcept { return self.m_sellQueue; }
    [[nodiscard]] auto&& orderIdCounter(this auto&& self) noexcept { return self.m_orderIdCounter; }
    [[nodiscard]] auto&& tradeIdCounter(this auto&& self) noexcept { return self.m_tradeIdCounter; }
    [[nodiscard]] auto&& orderToClientInfo(this auto&& self) noexcept { return self.m_order2clientCtx; }
    // FOR THE CHECKPOINT, which must carry the band with the book.
    //
    // A resumed book whose band state was not restored has m_bandRefCached == 0, and bandLimit()
    // treats a zero reference as "no band at all" -- so the first marketable order after a resume
    // walks the whole book instead of stopping at the band. The first print then seeds the reference
    // at that price, and every sane order afterwards is outside the band and refused.
    [[nodiscard]] auto&& bandSamples(this auto&& self) noexcept { return self.m_bandSamples; }
    [[nodiscard]] auto&& bandLastPrice(this auto&& self) noexcept { return self.m_bandLastPrice; }
    [[nodiscard]] auto&& bandRefCached(this auto&& self) noexcept { return self.m_bandRefCached; }
    [[nodiscard]] auto&& bandLastSampleTs(this auto&& self) noexcept { return self.m_bandLastSampleTs; }
    [[nodiscard]] auto&& bandSeeded(this auto&& self) noexcept { return self.m_bandSeeded; }
    [[nodiscard]] auto&& bandLastTradeTs(this auto&& self) noexcept { return self.m_bandLastTradeTs; }
    [[nodiscard]] auto&& bandRefusedSinceTrade(this auto&& self) noexcept { return self.m_bandRefusedSinceTrade; }
    [[nodiscard]] auto&& orderIdMap(this auto&& self) noexcept { return self.m_orderIdMap; }
    [[nodiscard]] taosim::decimal_t midPrice() const noexcept;
    [[nodiscard]] taosim::decimal_t bestBid() const noexcept;
    [[nodiscard]] taosim::decimal_t bestAsk() const noexcept;
    [[nodiscard]] std::optional<taosim::decimal_t> spread() const noexcept;
    [[nodiscard]] OptLevelRef bestBuyLevel() const noexcept;
    [[nodiscard]] OptLevelRef bestSellLevel() const noexcept;

    template<typename... Args>
    [[nodiscard]] MarketOrder::Ptr placeMarketOrder(OrderClientContext ctx, Args&&... args);

    template<typename... Args>
    [[nodiscard]] LimitOrder::Ptr placeLimitOrder(OrderClientContext ctx, Args&&... args);

    // Places under an id already issued from the shared counter (one the exchange minted for an
    // order the pool executed) rather than drawing a new one. Throws if the id is in use here.
    template<typename... Args>
    [[nodiscard]] LimitOrder::Ptr placeLimitOrderWithId(
        OrderID orderId, OrderClientContext ctx, Args&&... args);

    template<typename... Args>
    Trade::Ptr logTrade(Args&&... args);

    // How an order left the book, kept for the most recent departures so a late cancel can say which.
    enum class Departure : uint8_t
    {
        FILLED,
        CANCELLED
    };
    void placeOrder(const MarketOrder::Ptr& order);
    void placeOrder(const LimitOrder::Ptr& order);
    void placeLimitBuy(const LimitOrder::Ptr& order);
    void placeLimitSell(const LimitOrder::Ptr& order);
    bool cancelOrder(OrderID orderId, std::optional<taosim::decimal_t> volumeToCancel = {});
    // WHY A CANCEL FAILED: an order never here (or another agent's, which the caller judges), one that
    // filled, one already cancelled, or a volume that cuts to zero at the book's decimals, which is refused rather than
    // answered as a cancel of nothing. The names are the reasons the miner is told.
    enum class CancelOutcome : uint8_t
    {
        CANCELLED,
        ORDER_NOT_FOUND,
        ALREADY_FILLED,
        ALREADY_CANCELLED,
        ZERO_AFTER_CUT
    };
    [[nodiscard]] CancelOutcome tryCancelOrder(
        OrderID orderId, std::optional<taosim::decimal_t> volumeToCancel = {});
    [[nodiscard]] std::optional<Departure> departure(OrderID orderId) const noexcept;
    // Who owned an order that left the book, kept as long as how it left: a cancel naming another agent's order is
    // answered as not found, never with how that order ended.
    [[nodiscard]] std::optional<AgentId> departedOwner(OrderID orderId) const noexcept;
    // Restore un-executed volume onto a still-resting order (partial-fill reconciliation).
    // Updates BOTH the order and its price-level aggregate (by the order's totalVolume change) so
    // the L2 level stays consistent (a raw setVolume would desync the level and later underflow
    // it on cancel/match).
    bool restoreRestingOrderVolume(OrderID orderId, taosim::decimal_t deltaVolume);
    [[nodiscard]] std::optional<LimitOrder::Ptr> getOrder(OrderID orderId) const;
    void registerLimitOrder(const LimitOrder::Ptr& order);
    void unregisterLimitOrder(const LimitOrder::Ptr& order, Departure cause);
    taosim::decimal_t processAgainstTheBuyQueue(const Order::Ptr& order, taosim::decimal_t minPrice);
    taosim::decimal_t processAgainstTheSellQueue(const Order::Ptr& order, taosim::decimal_t maxPrice);
    [[nodiscard]] taosim::book::TickContainer* preventSelfTrade(
        taosim::book::TickContainer* queue,
        const LimitOrder::Ptr& iop,
        const Order::Ptr& order,
        AgentId agentId);
    void clearFilledOrders() noexcept;
    // The same for one agent's orders only, ahead of the next clear: an agent leaving the venue leaves no order whose
    // later departure would read an account it no longer holds. Returns how many it removed.
    size_t clearFilledOrdersOf(AgentId agentId) noexcept;

    // WHAT AN ORDER WAS AFTER IT LEFT THE BOOK. Unregistering drops the order and its client context
    // together, yet the exchange can still owe a fully matched order a remainder when the chain fills
    // it only in part, and that remainder must continue as the same order. Off by default; only the
    // exchange's remainder restore turns it on, so simulation records nothing.
    struct UnregisteredOrder
    {
        LimitOrder::Ptr order;
        OrderClientContext ctx;
        // The retention clock's block at its departure.
        uint64_t at{};
    };
    // A departed order is kept `horizon` blocks of the retention clock past its departure, and never beyond `ceiling`
    // of them: a remainder continuing it needs its stop, its take-profit and its settle flag.
    void retainUnregisteredOrders(uint64_t clock, uint64_t horizon, size_t ceiling) noexcept;
    // A departed order carried through a checkpoint.
    void restoreUnregisteredOrder(OrderID orderId, UnregisteredOrder departed);
    [[nodiscard]] const std::deque<OrderID>& unregisteredQueue() const noexcept { return m_unregisteredQueue; }
    [[nodiscard]] const UnregisteredOrder* unregisteredOrder(OrderID orderId) const noexcept;

    void printCSV(uint32_t depth) const;

    virtual void printCSV() const override { printCSV(5); }
    virtual void jsonSerialize(
        rapidjson::Document& json, const std::string& key = {}) const override;

    void invalidateTopOfBook() noexcept { m_topOfBook.invalidate(); }

    [[nodiscard]] taosim::decimal_t bandRef() const noexcept;
    void recordBandTrade(Timestamp ts, taosim::decimal_t price, AgentId maker, AgentId taker) noexcept;
    void sampleBandRef(Timestamp ts) noexcept;
    [[nodiscard]] taosim::decimal_t bandLimit(bool isBuy) const noexcept;
    // The band in force at ts: maxPriceBand, widened by the release rule while the band has refused a
    // marketable order and no trade has printed for bandReleaseAfter (see ExchangeAgentConfig).
    [[nodiscard]] double effectiveBand(Timestamp ts) const noexcept;
    // Called when a marketable remainder was stopped by the band rather than by its own limit or an
    // empty side; cleared by the next print that feeds the reference.
    void noteBandRefusal() noexcept;

private:
    struct TopOfBook
    {
        std::optional<std::reference_wrapper<TickContainer>> bestBuyLevel;
        std::optional<std::reference_wrapper<TickContainer>> bestSellLevel;
        bool isDirty{true};

        void invalidate() noexcept { isDirty = true; }
    };

    void refreshTopOfBook() const noexcept;

    void dumpCSVLOB(auto begin, auto end, uint32_t depth) const;

    void emitL2Signal([[maybe_unused]] auto&&... args) const { m_signals.L2(this); }
    void setupL2Signal();

    // Whether the order is an IOC or FOK, in which case what matching left of it has been cancelled.
    [[nodiscard]] bool cancelImmediateRemainder(const LimitOrder::Ptr& order);
    void cancelBandStoppedRemainder(const LimitOrder::Ptr& order);
    void announceCancellation(
        OrderID orderId, AgentId ownerId, taosim::decimal_t volume, std::string_view reason = {});

    Simulation* m_simulation;
    BookId m_id;
    // Slow trailing reference for the price band. Deliberately NOT bestBid/bestAsk: a band referenced to
    // top-of-book ratchets, because a match consumes the level and the next order gets fresh headroom.
    // This EMA moves only a little per trade, so walking it demands sustained volume rather than a burst.
    // Band reference: the MEDIAN of prices SAMPLED once per bandRefInterval of sim time.
    // Sampling (not per-trade averaging) is deliberate and closes two attacks: a burst of orders inside
    // one interval contributes at most ONE sample, so trade COUNT cannot drag the reference; and a
    // minimum-size "dust" print can only ever be one sample, not a vote proportional to its frequency.
    // The median then requires >50% of the window's samples to be captured, i.e. sustained control over
    // most of bandRefWindow, which is real capital and real time rather than a single batch.
    std::deque<taosim::decimal_t> m_bandSamples;
    taosim::decimal_t m_bandLastPrice{};      // prevailing price; survives quiet periods (never resets)
    taosim::decimal_t m_bandRefCached{};      // median, recomputed only when a sample is pushed
    Timestamp m_bandLastSampleTs{};
    bool m_bandSeeded{false};
    Timestamp m_bandLastTradeTs{};        // last print that fed the reference (self-trades excluded)
    bool m_bandRefusedSinceTrade{false};  // a marketable order was stopped by the band since that print
    Timestamp m_bandFirstRefusalTs{};     // when that first happened; the silence anchor when no print is known
    size_t m_maxDepth;
    size_t m_detailedDepth;
    BookSignals m_signals;
    std::shared_ptr<OrderID> m_orderIdCounter;
    std::shared_ptr<TradeID> m_tradeIdCounter;
    template<typename... Args>
    [[nodiscard]] LimitOrder::Ptr placeLimitOrderImpl(
        OrderID orderId, OrderClientContext ctx, Args&&... args);

    std::map<OrderID, LimitOrder::Ptr> m_orderIdMap;
    std::map<OrderID, OrderClientContext> m_order2clientCtx;
    std::map<OrderID, UnregisteredOrder> m_unregistered;
    std::deque<OrderID> m_unregisteredQueue;
    size_t m_unregisteredCapacity{0};
    uint64_t m_unregisteredClock{};
    struct DepartureRecord
    {
        Departure cause;
        std::optional<AgentId> owner;
    };
    std::unordered_map<OrderID, DepartureRecord> m_departures;
    std::deque<OrderID> m_departureQueue;
    static constexpr size_t s_departureCapacity{1u << 16};
    taosim::book::OrderContainer m_buyQueue;
    taosim::book::OrderContainer m_sellQueue;
    mutable TopOfBook m_topOfBook;
    bool m_initMode = false;

    friend class ::Simulation;
};

//-------------------------------------------------------------------------

template<typename... Args>
MarketOrder::Ptr Book::placeMarketOrder(OrderClientContext clientCtx, Args&&... args)
{
    static_assert(std::constructible_from<MarketOrder, OrderID, Args...>);
    const auto marketOrder =
        std::make_shared<MarketOrder>((*m_orderIdCounter)++, std::forward<Args>(args)...);
    m_order2clientCtx.insert({marketOrder->id(), clientCtx});
    m_signals.orderCreated(
        marketOrder, OrderContext{clientCtx.agentId, m_id, clientCtx.clientOrderId});
    placeOrder(marketOrder);
    m_order2clientCtx.erase(marketOrder->id());
    m_signals.orderLog(
        marketOrder, OrderContext{clientCtx.agentId, m_id, clientCtx.clientOrderId});
    return marketOrder;
}

//-------------------------------------------------------------------------

template<typename... Args>
LimitOrder::Ptr Book::placeLimitOrder(OrderClientContext clientCtx, Args&&... args)
{
    return placeLimitOrderImpl((*m_orderIdCounter)++, clientCtx, std::forward<Args>(args)...);
}

//-------------------------------------------------------------------------

template<typename... Args>
LimitOrder::Ptr Book::placeLimitOrderWithId(OrderID orderId, OrderClientContext clientCtx, Args&&... args)
{
    if (orderId >= *m_orderIdCounter || m_orderIdMap.contains(orderId)
        || m_order2clientCtx.contains(orderId)) {
        throw std::runtime_error{fmt::format(
            "Book {}: order id {} was not issued or is already in use", m_id, orderId)};
    }
    return placeLimitOrderImpl(orderId, clientCtx, std::forward<Args>(args)...);
}

//-------------------------------------------------------------------------

template<typename... Args>
LimitOrder::Ptr Book::placeLimitOrderImpl(OrderID orderId, OrderClientContext clientCtx, Args&&... args)
{
    static_assert(std::constructible_from<LimitOrder, OrderID, Args...>);
    const auto limitOrder = std::make_shared<LimitOrder>(orderId, std::forward<Args>(args)...);
    m_order2clientCtx.insert({limitOrder->id(), clientCtx});
    m_signals.orderCreated(
        limitOrder, OrderContext{clientCtx.agentId, m_id, clientCtx.clientOrderId});
    placeOrder(limitOrder);
    m_signals.orderLog(
        limitOrder, OrderContext{clientCtx.agentId, m_id, clientCtx.clientOrderId});
    return limitOrder;
}

//-------------------------------------------------------------------------

template<typename... Args>
Trade::Ptr Book::logTrade(Args&&... args)
{
    static_assert(std::constructible_from<Trade, TradeID, Args...>);
    // Assigned through the one shared entry point, so pool fills and matched fills
    // cannot drift into separate id spaces. A book always has a counter here.
    const auto trade = Trade::create(
        assignTradeId(m_tradeIdCounter).value(), std::forward<Args>(args)...);
    if (Trade::packRemaining) {
        trade->m_remaining = std::make_shared<Trade::Remaining>();  // filled by the caller once the fill has settled
    }
    m_signals.trade(trade, m_id);
    return trade;
}

//-------------------------------------------------------------------------

void Book::dumpCSVLOB(auto begin, auto end, uint32_t depth) const
{
    while (depth > 0 && begin != end) {
        const taosim::decimal_t totalVolume = [&] {
            // INITIALISE THE ACCUMULATOR. decimal_t is bdldfp::Decimal128, whose default constructor leaves
            // the value INDETERMINATE, so this summed each level starting from garbage. Two symptoms, one
            // cause, both visible in SelfTradePreventionTest.LimitOrderBuyCO:
            //   * level totals off by ~1e-10 (0.9999999999, 6.9999999999, 4.9999999998 where 1, 7, 5 belong)
            //     when the garbage happened to be a tiny negative;
            //   * whole levels MISSING from the dump, because `totalVolume > 0_dec` below tested a garbage
            //     sum and skipped a level that genuinely had volume.
            // Display-only: dumpCSVLOB feeds printCSV, which is test and debug output. Stored order volumes,
            // reservations, fills and accounting never pass through here, so the book's
            // invariants and notional identities hold whatever this prints.
            taosim::decimal_t totalVolume = 0_dec;
            for (auto it = begin->begin(); it != begin->end(); ++it) {
                const auto& order = *it;
                totalVolume += order->totalVolume();
            }
            return totalVolume;
        }();

        
        if (totalVolume > 0_dec) {
            std::cout
                << ","
                << begin->price()
                << ","
                << totalVolume;
        }

        --depth;
        ++begin;
    }
}

//-------------------------------------------------------------------------

}  // namespace taosim::book

//-------------------------------------------------------------------------
