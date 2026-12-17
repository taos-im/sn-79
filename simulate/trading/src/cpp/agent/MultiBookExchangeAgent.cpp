/*
 * SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#include "MultiBookExchangeAgent.hpp"

#include <taosim/accounting/LiftedOrder.hpp>
#include <magic_enum/magic_enum.hpp>

#include "Simulation.hpp"
#include <json_util.hpp>
#include <taosim/net/net.hpp>
#include <taosim/matching/FeePolicy.hpp>
#include <taosim/util/SLTPDebug.hpp>
#include <taosim/matching/TieredFeePolicy.hpp>
#include <taosim/matching/DynamicFeePolicy.hpp>
#include <taosim/matching/ZeroFeePolicy.hpp>
#include <taosim/book/FeeLogger.hpp>
#include "util.hpp"
#include "InstructionLogger.hpp"
#include <taosim/replay/helpers.hpp>

#include <boost/algorithm/string/erase.hpp>
#include <boost/uuid/random_generator.hpp>
#include <boost/uuid/uuid.hpp>
#include <boost/uuid/uuid_io.hpp>
#include <date/date.h>
#include <fmt/core.h>
#include <range/v3/algorithm/all_of.hpp>

#include <algorithm>
#include <chrono>
#include <memory>
#include <source_location>
#include <sstream>
#include <string_view>
#include <utility>

//-------------------------------------------------------------------------

MultiBookExchangeAgent::MultiBookExchangeAgent(Simulation* simulation) noexcept
    : Agent{simulation, "EXCHANGE"}
{}

//-------------------------------------------------------------------------

taosim::accounting::Account& MultiBookExchangeAgent::account(const LocalAgentId& agentId)
{
    return m_clearingManager->accounts()[agentId];
}

//-------------------------------------------------------------------------

taosim::process::Process* MultiBookExchangeAgent::process(const std::string& name, BookId bookId)
{
    return m_bookProcessManager->at(name).at(bookId).get();
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::checkMarginCall() noexcept
{
    taosim::decimal_t bestAsk{}, bestBid{};

    // A margin call is a forced close, so like an SL/TP close it is not refused for its size.
    const auto marginCallPayload = [](OrderDirection direction, taosim::decimal_t volume, BookId bookId,
                                      Currency currency, OrderID loanId) {
        auto payload = MessagePayload::create<PlaceOrderMarketPayload>(
            direction, volume, bookId, currency, std::nullopt, STPFlag::CO, loanId);
        payload->skipMinSizeCheck = true;
        return payload;
    };

    // A called position stays called until its loan is settled, so a margin call that found nothing to fill
    // against is placed again on a later step while the price stays beyond the call. Only the entries whose
    // loan is gone are dropped.
    const auto dropSettled = [this](auto& levels, BookId bookId, auto first, auto last) {
        for (auto level = first; level != last; ) {
            std::erase_if(level->second, [&](const auto& ctx) {
                if (accounts()[ctx.agentId][bookId].getLoan(ctx.orderId).has_value()) return false;
                m_clearingManager->forgetMarginCallRefusal(ctx.agentId, bookId, ctx.orderId);
                return true;
            });
            level = level->second.empty() ? levels.erase(level) : std::next(level);
        }
    };

    for (const auto book : m_books) {
        const auto bookId = book->id();

        //-------------------------- Margin Buying orders ------------------------
        if (!book->buyQueue().empty()){
            
            auto bestBuyDeque = &book->buyQueue().back();
            bestBid = bestBuyDeque->price();
            auto& m_marginBuy = m_clearingManager->marginBuys();
            
            if (!m_marginBuy.empty()){
                auto& marginBuyOrders = m_marginBuy.at(bookId);

                auto it = marginBuyOrders.upper_bound(bestBid);

                for (auto tempIt = it; tempIt != marginBuyOrders.end(); ++tempIt) {
                    const auto& ids = tempIt->second;
                    for (auto idIt = ids.begin(); idIt != ids.end(); ++idIt) {

                        const auto& loan = accounts()[idIt->agentId][bookId].getLoan(idIt->orderId);
                        // A margin call closes the whole loan, sized as a full close is.
                        const auto closeSize = loan.has_value()
                            ? m_clearingManager->closeOrderSize(bookId, idIt->agentId, loan->get())
                            : std::nullopt;
                        if (closeSize.has_value()){
                            taosim::decimal_t remainingVolume = *closeSize;

                            simulation()->logDebug("Margin Call for BUY order #{} of agent {} at price {} (marginCall:{}) in Book {} for volume {}x{}",
                                idIt->orderId,
                                idIt->agentId,
                                bestBid,
                                loan->get().marginCallPrice(),
                                simulation()->bookIdCanon(bookId),
                                taosim::util::dec1p(loan->get().leverage()),
                                remainingVolume
                            );

                            taosim::util::SLTPDebugger::log(
                                "margin-call cleanup (BUY): order#{} agent#{} book={}",
                                idIt->orderId, idIt->agentId, bookId);
                            m_sltpContainer.removeOrder(bookId, idIt->orderId);

                            if (idIt->agentId < 0){

                                simulation()->dispatchMessageWithPriority(
                                    simulation()->currentTimestamp(),
                                    0,
                                    accounts().idBimap().right.at(idIt->agentId),
                                    name(),
                                    "PLACE_ORDER_MARKET_MC",
                                    marginCallPayload(
                                        OrderDirection::SELL, remainingVolume, bookId, Currency::QUOTE, idIt->orderId),
                                    m_marginCallCounter++
                                );

                            } else {

                                simulation()->dispatchMessageWithPriority(
                                    simulation()->currentTimestamp(),
                                    0,
                                    "DISTRIBUTED_PROXY_AGENT",
                                    name(),
                                    "DISTRIBUTED_PLACE_ORDER_MARKET_MC",
                                    MessagePayload::create<DistributedAgentResponsePayload>(
                                        idIt->agentId,
                                        marginCallPayload(
                                            OrderDirection::SELL, remainingVolume, bookId, Currency::QUOTE, idIt->orderId)
                                    ),
                                    m_marginCallCounter++
                                );

                            }

                            

                            // throw std::runtime_error("\n#################    CHECK THE RESULT     ##################\n");
                        }
                    }
                }
                dropSettled(marginBuyOrders, bookId, it, marginBuyOrders.end());
            }
        }

        //-------------------------- Short Selling orders ------------------------
        if (!book->sellQueue().empty()){
            auto bestSellDeque = &book->sellQueue().front();
            bestAsk = bestSellDeque->price();
            auto& m_marginSell = m_clearingManager->marginSells();
            
            if (!m_marginSell.empty()){
                auto& marginSellOrders = m_marginSell.at(bookId);

                auto it = marginSellOrders.lower_bound(bestAsk);

                for (auto tempIt = marginSellOrders.begin(); tempIt != it; ++tempIt) {

                    const auto& ids = tempIt->second;
                    
                    for (auto idIt = ids.begin(); idIt != ids.end(); ++idIt) {

                        const auto& loan = accounts()[idIt->agentId][bookId].getLoan(idIt->orderId);
                        const auto closeSize = loan.has_value()
                            ? m_clearingManager->closeOrderSize(bookId, idIt->agentId, loan->get())
                            : std::nullopt;
                        if (closeSize.has_value()){
                            taosim::decimal_t remainingVolume = *closeSize;


                            simulation()->logDebug("Margin Call for SELL order #{} of agent {} at price {} (marginCall:{}) in Book {} for volume {}x{}",
                                idIt->orderId,
                                idIt->agentId,
                                bestAsk,
                                loan->get().marginCallPrice(),
                                simulation()->bookIdCanon(bookId),
                                taosim::util::dec1p(loan->get().leverage()),
                                remainingVolume
                            );

                            taosim::util::SLTPDebugger::log(
                                "margin-call cleanup (SELL): order#{} agent#{} book={}",
                                idIt->orderId, idIt->agentId, bookId);
                            m_sltpContainer.removeOrder(bookId, idIt->orderId);

                            if (idIt->agentId < 0){

                                simulation()->dispatchMessageWithPriority(
                                    simulation()->currentTimestamp(),
                                    0,
                                    accounts().idBimap().right.at(idIt->agentId),
                                    name(),
                                    "PLACE_ORDER_MARKET_MC",
                                    marginCallPayload(
                                        OrderDirection::BUY, remainingVolume, bookId, Currency::BASE, idIt->orderId),
                                    m_marginCallCounter++
                                );

                            } else {

                                simulation()->dispatchMessageWithPriority(
                                    simulation()->currentTimestamp(),
                                    0,
                                    "DISTRIBUTED_PROXY_AGENT",
                                    name(),
                                    "DISTRIBUTED_PLACE_ORDER_MARKET_MC",
                                    MessagePayload::create<DistributedAgentResponsePayload>(
                                        idIt->agentId,
                                        marginCallPayload(
                                            OrderDirection::BUY, remainingVolume, bookId, Currency::BASE, idIt->orderId)
                                    ),
                                    m_marginCallCounter++
                                );
                            }
                        }   
                    }   
                }
                dropSettled(marginSellOrders, bookId, marginSellOrders.begin(), it);
            }
        }
    }
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::configure(const pugi::xml_node& node)
{
    static constexpr auto ctx = std::source_location::current().function_name();

    Agent::configure(node);

    m_config.configure(node);
    if (simulation()->blockIdx() == 0) {
        const auto& p = m_config.parameters();
        fmt::println(
            "Exchange precision: price={} volume={} base={} quote={} decimals",
            p.priceIncrementDecimals, p.volumeIncrementDecimals,
            p.baseIncrementDecimals, p.quoteIncrementDecimals);
    }

    m_dirtyAccountsOnly = node.attribute("dirtyAccountsOnly").as_bool();
    m_fullAccountsEvery = fullAccountsEveryOf(node);

    // TODO: split this function up.
    try {
        m_config2 = taosim::exchange::makeExchangeConfig(node);

        // Stated at startup so a run's own log is evidence of which floors were active, rather than
        // that having to be inferred from whichever config file is on disk when someone later looks.
        // Must come AFTER m_config2 is assigned: printed before it, this reported 0.0 for both floors
        // on a correctly configured exchange.
        if (simulation()->blockIdx() == 0) {
            fmt::println(
                "Exchange order floors: minOrderSize={} alpha, minQuoteOrderSize={} quote{}",
                m_config2.minOrderSize, m_config2.minQuoteOrderSize,
                m_config2.minQuoteOrderSize <= 0_dec ? " (quote floor DISABLED)" : "");
        }

        const auto booksNode = node.child("Books");
        const uint32_t bookCount = booksNode.attribute("instanceCount").as_uint();
        const size_t maxDepth = booksNode.attribute("maxDepth").as_ullong(21);
        const size_t detailedDepth = booksNode.attribute("detailedDepth").as_ullong(5);

        m_bookProcessManager = taosim::book::BookProcessManager::fromXML(
            booksNode,
            const_cast<Simulation*>(simulation()),
            &m_config2,
            simulation()->sharedResources());

        if (auto feePolicy = std::string_view{node.child("FeePolicy").attribute("type").as_string()};
            feePolicy == "dynamic")
        {
            simulation()->logDebug("DYNAMIC FEE POLICY");
            m_clearingManager = std::make_unique<taosim::matching::ClearingManager>(
                this,
                bookCount,
                std::make_unique<taosim::matching::FeePolicyWrapper>(
                    taosim::matching::DynamicFeePolicy::fromXML(
                        node.child("FeePolicy"), const_cast<Simulation*>(simulation())),
                    &accounts()),
                taosim::matching::OrderPlacementValidator::Parameters{
                    .volumeIncrementDecimals = m_config.parameters().volumeIncrementDecimals,
                    .priceIncrementDecimals = m_config.parameters().priceIncrementDecimals,
                    .baseIncrementDecimals = m_config.parameters().baseIncrementDecimals,
                    .quoteIncrementDecimals = m_config.parameters().quoteIncrementDecimals
                });
        }
        else if (feePolicy == "tiered") {
            m_clearingManager = std::make_unique<taosim::matching::ClearingManager>(
                this,
                bookCount,
                std::make_unique<taosim::matching::FeePolicyWrapper>(
                    taosim::matching::TieredFeePolicy::fromXML(
                        node.child("FeePolicy"), const_cast<Simulation*>(simulation())),
                    &accounts()),
                taosim::matching::OrderPlacementValidator::Parameters{
                    .volumeIncrementDecimals = m_config.parameters().volumeIncrementDecimals,
                    .priceIncrementDecimals = m_config.parameters().priceIncrementDecimals,
                    .baseIncrementDecimals = m_config.parameters().baseIncrementDecimals,
                    .quoteIncrementDecimals = m_config.parameters().quoteIncrementDecimals
                });

            simulation()->logDebug("TIERED FEE POLICY");
            int c = 0;
            if (auto* tiered = dynamic_cast<taosim::matching::TieredFeePolicy*>(
                    m_clearingManager->feePolicy()->defaultPolicy())) {
                for (auto& tier : tiered->tiers()) {
                    simulation()->logDebug("TIER {} : VOL >= {} | MAKER {} TAKER {}", c, 
                        tier.volumeRequired, 
                        tier.makerFeeRate, tier.takerFeeRate
                    );
                    c++;
                }
            }
        }
        else {
            simulation()->logDebug("ZERO FEE POLICY");
            m_clearingManager = std::make_unique<taosim::matching::ClearingManager>(
                this,
                bookCount,
                std::make_unique<taosim::matching::FeePolicyWrapper>(
                    std::make_unique<taosim::matching::ZeroFeePolicy>(),
                    &accounts()
                ),
                taosim::matching::OrderPlacementValidator::Parameters{
                    .volumeIncrementDecimals = m_config.parameters().volumeIncrementDecimals,
                    .priceIncrementDecimals = m_config.parameters().priceIncrementDecimals,
                    .baseIncrementDecimals = m_config.parameters().baseIncrementDecimals,
                    .quoteIncrementDecimals = m_config.parameters().quoteIncrementDecimals
                });
        }

        const auto balancesNode = node.child("Balances");
        const auto baseNode = balancesNode.child("Base");
        const auto quoteNode = balancesNode.child("Quote");

        std::chrono::system_clock::time_point startTimePoint;
        std::string L2LogTag;
        int L2Depth;
        std::string L3LogTag;
        std::string feeLogTag;
        pugi::xml_node loggingNode;
        pugi::xml_node L2Node;
        pugi::xml_node L3Node;
        pugi::xml_node feeLogNode;
        pugi::xml_node replayNode;
        if (loggingNode = node.child("Logging")) {
            std::istringstream in{loggingNode.attribute("startDate").as_string()};
            // TODO: Handle the timezone
            date::from_stream(in, "%Y-%m-%d %H:%M:%S", startTimePoint);
            if (L2Node = loggingNode.child("L2")) {
                L2LogTag = L2Node.attribute("tag").as_string();
                L2Depth = L2Node.attribute("depth").as_int(21);
            }
            if (L3Node = loggingNode.child("L3")) {
                L3LogTag = L3Node.attribute("tag").as_string();
            }
            if (feeLogNode = loggingNode.child("FeeLog")) {
                feeLogTag = feeLogNode.attribute("tag").as_string();
            }
            replayNode = loggingNode.child("Replay");
        }

        m_L3Record = taosim::event::L3RecordContainer{bookCount};
        m_acdClocks.assign(bookCount, taosim::book::AcdClockRegistry{});
        m_wakeupChains.assign(bookCount, taosim::book::WakeupChainRegistry{});

        m_L2Loggers.resize(bookCount);
        m_L3EventLoggers.resize(bookCount);
        m_feeLoggers.resize(bookCount);
        m_sltpContainer.resize(bookCount);

        // SL/TP plumbing: closing market orders go through the agent's
        // normal local message path, so accounting, validation and
        // matching all stay on the standard flow.
        m_sltpContainer.setDispatch(
            [this](const taosim::matching::SLTPEntry& entry, taosim::decimal_t observedPrice) {
                fmt::println("{} | SLTP DISPATCH {} | AGENT #{} BOOK {} : "
                    "closingSide={} volume={} currency={} observedPrice={}",
                    simulation()->currentTimestamp(),
                    entry.isSL ? "SL" : "TP",
                    entry.agentId, simulation()->bookIdCanon(entry.bookId),
                    std::to_underlying(entry.closingSide),
                    entry.volume,
                    std::to_underlying(entry.currency),
                    observedPrice);
                auto pld = MessagePayload::create<PlaceOrderMarketPayload>();
                pld->direction = entry.closingSide;
                // SLTPEntry.volume = trade->volume() (pre-fee BASE). For a close SELL
                // (BUY position), the agent only received volume*(1-takerFee) BASE, so
                // canReserve(volume) can fail by exactly one fee quantum when the agent's
                // free BASE is nearly exhausted.  Cap to actual free BASE so the close
                // always executes and produces a fill/badge even in that edge case.
                pld->volume = entry.volume;
                if (entry.closingSide == OrderDirection::SELL
                        && entry.currency == Currency::BASE
                        && entry.agentId >= 0) {
                    const taosim::decimal_t freeBase =
                        accounts()[entry.agentId][entry.bookId].base.getFree();
                    if (freeBase <= 0_dec) {
                        fmt::println("{} | SLTP CLOSE {} | AGENT #{} BOOK {} : "
                            "no free BASE ({}) — skipping close order",
                            simulation()->currentTimestamp(),
                            entry.isSL ? "SL" : "TP",
                            entry.agentId, simulation()->bookIdCanon(entry.bookId),
                            freeBase);
                        return;
                    }
                    if (pld->volume > freeBase) {
                        fmt::println("{} | SLTP CLOSE {} | AGENT #{} BOOK {} : "
                            "volume {} > freeBase {} — capping to freeBase",
                            simulation()->currentTimestamp(),
                            entry.isSL ? "SL" : "TP",
                            entry.agentId, simulation()->bookIdCanon(entry.bookId),
                            pld->volume, freeBase);
                        pld->volume = freeBase;
                    }
                }
                pld->leverage = entry.leverage;
                pld->bookId = entry.bookId;
                // entry.volume is always in BASE units (trade->volume()).  Using the
                // original order's currency (e.g. QUOTE) would mis-interpret the BASE
                // volume as a QUOTE amount and compute a micro BASE order that fails
                // min-size.  Always close in BASE so the validator uses volume directly.
                pld->currency = Currency::BASE;
                pld->clientOrderId = entry.clientCtx.clientOrderId;
                pld->delegate = entry.clientCtx.delegate;
                pld->skipMinSizeCheck = true;
                pld->closeReason = entry.isSL ? 1 : 2;
                pld->originatingOrderId = entry.originatingOrderId;
                if (entry.agentId < 0) {
                    simulation()->dispatchMessage(
                        simulation()->currentTimestamp(),
                        Timestamp{},
                        accounts().idBimap().right.at(entry.agentId),
                        name(),
                        "PLACE_ORDER_MARKET",
                        pld);
                } else {
                    // Self-dispatch: send to the exchange itself so the close is
                    // processed directly by handleDistributedPlaceMarketOrder without
                    // a validator round-trip.  In sim mode execute() is a no-op, so
                    // routing via DISTRIBUTED_PROXY_AGENT would silently drop the order.
                    simulation()->dispatchMessage(
                        simulation()->currentTimestamp(),
                        Timestamp{},
                        name(),
                        name(),
                        "DISTRIBUTED_PLACE_ORDER_MARKET",
                        MessagePayload::create<DistributedAgentResponsePayload>(
                            entry.agentId,
                            pld));
                }
            });

        using IdCounters = std::tuple<decltype(m_orderIdCounter), decltype(m_tradeIdCounter)>;
        std::tie(m_orderIdCounter, m_tradeIdCounter) = [&] -> IdCounters {
            if (!node.attribute("sharedQuoteBalances").as_bool()) {
                return {nullptr, nullptr};
            }
            return {std::make_shared<OrderID>(), std::make_shared<TradeID>()};
        }();

        for (BookId bookId{}; bookId < bookCount; ++bookId) {
            auto book = std::make_shared<taosim::book::Book>(
                simulation(), bookId, maxDepth, detailedDepth, m_orderIdCounter, m_tradeIdCounter);
            book->signals().orderCreated.connect(
                [this](Order::Ptr order, OrderContext ctx) { orderCallback(order, ctx); });
            book->signals().orderLog.connect(
                [this](Order::Ptr order, OrderContext ctx) { orderLogCallback(order, ctx); });
            book->signals().trade.connect(
                [this](Trade::Ptr trade, BookId bookId) { tradeCallback(trade, bookId); });
            book->signals().unregister.connect(
                [this](LimitOrder::Ptr order, BookId bookId) {
                    unregisterLimitOrderCallback(order, bookId);
                });
            book->signals().cancelOrderDetails.connect(
                [this](LimitOrder::Ptr order, taosim::decimal_t volumeToCancel, BookId bookId) {
                    m_clearingManager->handleCancelOrder({
                        .bookId = bookId,
                        .order = order,
                        .volumeToCancel = volumeToCancel
                    });
                    m_L3Record.at(bookId).push(taosim::event::CancellationEvent(
                        taosim::event::Cancellation(order->id(), volumeToCancel),
                        simulation()->currentTimestamp(),
                        order->price(),
                        order->direction(),
                        order->leverage()
                    ));
                    // Debit canceled volume from the SL/TP side store; no-op
                    // for unflagged orders. Without this, fully-canceled
                    // SLTP orders leak their orderInfo template forever.
                    m_sltpContainer.onOrderCanceled(bookId, order->id(), volumeToCancel);
                });
            book->signals().marketOrderProcessed.connect(
                [this](MarketOrder::Ptr marketOrder, OrderContext ctx) {
                    marketOrderProcessedCallback(marketOrder, ctx);
                });
            // A ghosted remainder (tradeRemaining) is published as a cancel of what it held, so a book kept from the
            // events drops it too.
            book->signals().ghost.connect(
                [this](LimitOrder::Ptr order, taosim::decimal_t volume, BookId bookId) {
                    const taosim::event::Cancellation cancellation{order->id(), volume};
                    m_L3Record.at(bookId).push(taosim::event::CancellationEvent(
                        cancellation, simulation()->currentTimestamp(), order->price(), order->direction(),
                        order->leverage()));
                    const auto& info = m_books.at(bookId)->orderToClientInfo();
                    const auto it = info.find(order->id());
                    m_signals.at(bookId)->cancelLog(CancellationWithLogContext(
                        cancellation,
                        std::make_shared<CancellationLogContext>(
                            it != info.end() ? it->second.agentId : AgentId{}, bookId,
                            simulation()->currentTimestamp())));
                });
            // SL/TP price feed: project Book trade events to
            // (bookId, latest price) and forward to the container.
            m_sltpContainer.priceFeed(bookId) =
                book->signals().trade.connect(
                    [this, bookId](Trade::Ptr trade, BookId) {
                        m_sltpContainer.onPriceUpdate(bookId, trade->price());
                    });
            m_books.push_back(book);
            m_signals[bookId] = std::make_unique<taosim::matching::ExchangeSignals>();
            m_signals[bookId]->lateAnswer = &m_lateAnswer;
            const BookId bookIdCanon = simulation()->bookIdCanon(bookId);
            if (loggingNode) {
                if (L2Node) {
                    const fs::path logPath =
                        simulation()->logDir() / fmt::format(
                            "{}L2-{}.log",
                            !L2LogTag.empty() ? L2LogTag + "-" : "",
                            bookIdCanon);
                    m_L2Loggers[bookId] = std::make_unique<taosim::book::L2Logger>(
                        logPath,
                        L2Depth,
                        startTimePoint,
                        book->signals().L2,
                        simulation());
                }
                if (L3Node) {
                    const fs::path logPath =
                        simulation()->logDir() / fmt::format(
                            "{}L3-{}.log",
                            !L3LogTag.empty() ? L3LogTag + "-" : "",
                            bookIdCanon);
                    m_L3EventLoggers[bookId] = std::make_unique<taosim::book::L3EventLogger>(
                        logPath,
                        startTimePoint,
                        m_signals.at(bookId)->L3,
                        simulation());
                }
                if (feeLogNode) {
                    const fs::path logPath =
                        simulation()->logDir() / fmt::format(
                            "{}fees-{}.log",
                            !feeLogTag.empty() ? feeLogTag + "-" : "",
                            bookIdCanon);
                    m_feeLoggers[bookId] = std::make_unique<taosim::book::FeeLogger>(
                        logPath,
                        startTimePoint,
                        m_signals.at(bookId)->feeLog,
                        simulation());
                }
                if (replayNode) {
                    m_replayLog = true;
                    const fs::path path =
                        simulation()->logDir() / fmt::format("Replay-{}.log", bookIdCanon);
                    m_replayEventLoggers.push_back(
                        std::make_unique<taosim::matching::ReplayEventLogger>(
                            path, startTimePoint, simulation()));
                }
            }
        }

        m_statsHub = std::make_unique<taosim::stats::StatsHub>(
            taosim::stats::StatsHub::Desc{
                .books = m_books,
                .now = [this] { return simulation()->currentTimestamp(); },
                .barPeriod = node.attribute("statsBarPeriod").as_ullong(1'000'000'000),
                .barCapacity = node.attribute("statsBarCapacity").as_uint(3600)});

        simulation()->signals().step.connect([this] { sweepWakeupChains(); });

        auto doc = std::make_shared<pugi::xml_document>();
        doc->append_copy(balancesNode);
        m_clearingManager->accounts().setAccountTemplate([this, doc, bookCount] {
            const pugi::xml_node balancesNode = doc->child("Balances");
            const taosim::accounting::RoundParams roundParams{
                .baseDecimals = m_config.parameters().baseIncrementDecimals,
                .quoteDecimals = m_config.parameters().quoteIncrementDecimals};
            if (sharedQuoteBalances()) {
                // One Balances copied per book: the copies share the quote Balance,
                // giving accounts stamped from this template (registerRemote in
                // particular) the same portfolio-quote topology as local agents.
                // Without this, remote accounts silently held per-book quotes, and
                // the checkpoint restore's shared-topology re-link then discarded
                // every non-first-book quote reservation they had.
                return taosim::accounting::Account{
                    bookCount,
                    taosim::accounting::Balances::fromXML(
                        balancesNode, roundParams, &simulation()->rng())};
            }
            taosim::accounting::Account accountTemplate;
            for (auto bookId : views::iota(BookId{}, bookCount)) {
                accountTemplate.holdings().push_back(
                    taosim::accounting::Balances::fromXML(
                        balancesNode,
                        taosim::accounting::RoundParams{
                            .baseDecimals = m_config.parameters().baseIncrementDecimals,
                            .quoteDecimals = m_config.parameters().quoteIncrementDecimals},
                        &simulation()->rng()));
                accountTemplate.activeOrders().emplace_back();
            }
            return accountTemplate;
        });

        if (const uint32_t remoteAgentCount = node.attribute("remoteAgentCount").as_uint()) {
            for (AgentId agentId{}; agentId < remoteAgentCount; ++agentId) {
                m_clearingManager->accounts().registerRemote();
            }
        }

        simulation()->signals().agentsCreated.connect([=, this] {
            if (!balancesNode.attribute("log").as_bool()) return;
            for (BookId bookId = 0; bookId < bookCount; ++bookId) {
                auto balanceLogger = std::make_unique<taosim::accounting::BalanceLogger>(
                    simulation()->logDir() / fmt::format("bals-{}.log", bookId),
                    m_signals.at(bookId)->L3,
                    &accounts());
                m_balanceLoggers.push_back(std::move(balanceLogger));
            }
        });
        simulation()->signals().agentsCreated.connect([this] {
            if (!m_replayLog) return;
            rapidjson::Document json{rapidjson::kObjectType};
            auto& allocator = json.GetAllocator();
            for (const auto& [agentId, acct] : accounts()) {
                json.AddMember(
                    rapidjson::Value{std::to_string(agentId).c_str(), allocator},
                    [&] {
                        rapidjson::Document balancesJson{rapidjson::kArrayType, &allocator};
                        for (const auto& bals : acct) {
                            rapidjson::Document balanceJson{rapidjson::kObjectType, &allocator};
                            balanceJson.AddMember(
                                "base",
                                taosim::json::packedDecimal2json(bals.base.getTotal(), allocator),
                                allocator);
                            balanceJson.AddMember(
                                "quote",
                                taosim::json::packedDecimal2json(bals.quote->getTotal(), allocator),
                                allocator);
                            balancesJson.PushBack(balanceJson, allocator);
                        }
                        return balancesJson;
                    }().Move(),
                    allocator);
            }
            std::ofstream ofs{
                simulation()->logDir() /
                fmt::format(
                    "Replay-Balances-{}-{}.json",
                    simulation()->bookIdCanon(0),
                    simulation()->bookIdCanon(m_books.size() - 1))};
            taosim::json::dumpJson(
                json, ofs, taosim::json::FormatOptions{.indent = taosim::json::IndentOptions{}});
        });
    }
    catch (...) {
        handleException();
    }
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::recordPoolMarketTerms(TradeID id, PlaceOrderMarketPayload::Ptr market) noexcept
{
    if (const auto it = m_poolPlacements.find(id); it != m_poolPlacements.end()) it->second.market = std::move(market);
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::recordPoolPlacement(
    TradeID id, AgentId agentId, PlaceOrderLimitPayload::Ptr order, std::optional<OrderID> orderId) noexcept
{
    // The deadline in SECONDS from the block's chain time: the block this placement is made in plus the order's period.
    std::optional<Timestamp> gttDeadline;
    if (order && order->expiryPeriod) {
        const auto blockTs = simulation()->blockTimestamp();
        const auto nowSeconds = blockTs != 0 ? blockTs / 1'000'000'000ULL : simulation()->currentTimestamp();
        gttDeadline = nowSeconds + *order->expiryPeriod / 1'000'000'000ULL;
    }
    const auto inserted = m_poolPlacements.insert_or_assign(
        id,
        PoolPlacement{
            .agentId = agentId,
            .order = order,
            .orderId = orderId,
            .gttDeadline = gttDeadline,
            .at = m_retentionClock,
            .resume = simulation()->resumeCount()})
        .second;
    if (inserted) { m_poolPlacementOrder.push_back(id); }
    // A memory ceiling only: the horizon releases placements (releaseAgedPoolPlacements).
    while (m_poolPlacementOrder.size() > s_poolPlacementCeiling) {
        m_poolPlacements.erase(m_poolPlacementOrder.front());
        m_poolPlacementOrder.pop_front();
    }
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::releaseAgedPoolPlacements(uint64_t horizon) noexcept
{
    while (!m_poolPlacementOrder.empty()) {
        const auto it = m_poolPlacements.find(m_poolPlacementOrder.front());
        if (it != m_poolPlacements.end()) {
            if (it->second.at + horizon > m_retentionClock) { break; }
            m_poolPlacements.erase(it);
        }
        m_poolPlacementOrder.pop_front();
    }
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::receiveMessage(Message::Ptr msg)
{
    try {
        if (msg->type.starts_with("DISTRIBUTED")) {
            return handleDistributedMessage(msg);
        }
        handleLocalMessage(msg);
    }
    catch (...) {
        handleException();
    }
}

//-------------------------------------------------------------------------

// Reseeds any token-passing wakeup chain that missed its deadline. Runs once per step,
// after the queue has been drained to the step boundary, so a token still in flight
// within the step is never mistaken for a lost one.
//
// The repair is a plain WAKEUP to one instance of the class, which is exactly what the
// chain's own seed does at simulation start. It draws no rng and picks its target by a
// rotating cursor, so a repair cannot shift the rng stream and make the rest of the run
// incomparable to a healthy one.
void MultiBookExchangeAgent::sweepWakeupChains()
{
    const Timestamp now = simulation()->currentTimestamp();
    const Timestamp grace = std::max(simulation()->time().step, Timestamp{1});

    for (BookId bookId{}; bookId < m_wakeupChains.size(); ++bookId) {
        for (const auto& [key, target] : m_wakeupChains[bookId].collectOverdue(now, grace)) {
            if (simulation()->localAgentManager()->findByName(target) == nullptr) {
                // Reseeding at a name nobody answers to would leave the chain dead while
                // the fault counter kept rising, so say so instead.
                fmt::println(
                    "WAKEUPCHAIN {{\"event\":\"reseed_target_missing\",\"chain\":\"{}\","
                    "\"book\":{},\"target\":\"{}\",\"t\":{}}}",
                    key, simulation()->bookIdCanon(bookId), target, now);
                std::fflush(stdout);
                continue;
            }
            fmt::println(
                "WAKEUPCHAIN {{\"event\":\"reseed\",\"chain\":\"{}\",\"book\":{},"
                "\"target\":\"{}\",\"t\":{},\"count\":{}}}",
                key, simulation()->bookIdCanon(bookId), target, now,
                m_wakeupChains[bookId].find(key)->reseedCount);
            std::fflush(stdout);
            simulation()->dispatchMessage(
                now,
                1,
                name(),
                target,
                "WAKEUP",
                MessagePayload::create<WakeupPayload>(bookId));
        }
    }
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleException()
{
    try {
        throw;
    }
    catch (const std::exception& e) {
        fmt::println("{}", e.what());
        throw;
    }
}

//-------------------------------------------------------------------------

namespace
{

enum class DistributedRequest
{
    PLACE_ORDER_MARKET,
    PLACE_ORDER_LIMIT,
    RETRIEVE_ORDERS,
    CANCEL_ORDERS,
    CLOSE_POSITIONS,
    RESET_AGENT,
    REPLACE_ORDER
};

// Each family is named by exactly one type; the margin call is the exchange's own market order.
[[nodiscard]] std::optional<DistributedRequest> distributedRequest(std::string_view type) noexcept
{
    using enum DistributedRequest;
    if (type == "DISTRIBUTED_PLACE_ORDER_MARKET" || type == "DISTRIBUTED_PLACE_ORDER_MARKET_MC") {
        return PLACE_ORDER_MARKET;
    }
    if (type == "DISTRIBUTED_PLACE_ORDER_LIMIT") return PLACE_ORDER_LIMIT;
    if (type == "DISTRIBUTED_RETRIEVE_ORDERS") return RETRIEVE_ORDERS;
    if (type == "DISTRIBUTED_CANCEL_ORDERS" || type == "DISTRIBUTED_EXPIRE_ORDERS") return CANCEL_ORDERS;
    if (type == "DISTRIBUTED_CLOSE_POSITIONS") return CLOSE_POSITIONS;
    if (type == "DISTRIBUTED_RESET_AGENT") return RESET_AGENT;
    if (type == "DISTRIBUTED_REPLACE_ORDER") return REPLACE_ORDER;
    return std::nullopt;
}

[[nodiscard]] bool carriesItsPayload(DistributedRequest request, const MessagePayload::Ptr& payload)
{
    using enum DistributedRequest;
    switch (request) {
        case PLACE_ORDER_MARKET: return std::dynamic_pointer_cast<PlaceOrderMarketPayload>(payload) != nullptr;
        case PLACE_ORDER_LIMIT: return std::dynamic_pointer_cast<PlaceOrderLimitPayload>(payload) != nullptr;
        case RETRIEVE_ORDERS: return std::dynamic_pointer_cast<RetrieveOrdersPayload>(payload) != nullptr;
        case CANCEL_ORDERS: return std::dynamic_pointer_cast<CancelOrdersPayload>(payload) != nullptr;
        case CLOSE_POSITIONS: return std::dynamic_pointer_cast<ClosePositionsPayload>(payload) != nullptr;
        case RESET_AGENT: return std::dynamic_pointer_cast<ResetAgentsPayload>(payload) != nullptr;
        case REPLACE_ORDER: {
            const auto replace = std::dynamic_pointer_cast<ReplaceOrderPayload>(payload);
            return replace != nullptr && replace->replacement != nullptr;
        }
    }
    return false;
}

// The book an order, a retrieve or a close names, read from a payload carriesItsPayload accepted. A cancel
// answers for a book it does not find itself, and a reset names none.
[[nodiscard]] std::optional<BookId> bookNamed(DistributedRequest request, const MessagePayload::Ptr& payload)
{
    using enum DistributedRequest;
    switch (request) {
        case PLACE_ORDER_MARKET: return std::static_pointer_cast<PlaceOrderMarketPayload>(payload)->bookId;
        case PLACE_ORDER_LIMIT: return std::static_pointer_cast<PlaceOrderLimitPayload>(payload)->bookId;
        case RETRIEVE_ORDERS: return std::static_pointer_cast<RetrieveOrdersPayload>(payload)->bookId;
        case CLOSE_POSITIONS: return std::static_pointer_cast<ClosePositionsPayload>(payload)->bookId;
        case REPLACE_ORDER: return std::static_pointer_cast<ReplaceOrderPayload>(payload)->replacement->bookId;
        case CANCEL_ORDERS:
        case RESET_AGENT: return std::nullopt;
    }
    return std::nullopt;
}

// A resting GTT order's expiry: the exchange's own cancel at the order's deadline, in the stepped simulation only.
// A host whose clock does not advance between instructions expires GTT orders itself.
//
// OCCURRENCE AT THE DEADLINE, DELAY ZERO. respondToMessage answers a message with the same latency the message took to
// arrive (arrival - occurrence), the symmetric network model. Scheduled as (now, expiryPeriod) the expiry arrived with a
// latency of one whole expiry period, so the owner learned of it one expiry period late.
// A message that occurs at the deadline and arrives at the deadline answers at the deadline. Only an
// order that rests has anything to expire: one filled whole on arrival queued a no-op expiry held in the queue and
// every checkpoint until its deadline.
void queueExpiry(
    Simulation* simulation,
    const std::string& exchangeName,
    const Message& msg,
    AgentId agentId,
    const PlaceOrderLimitPayload& order,
    OrderID orderId,
    bool rests)
{
    if (order.timeInForce != taosim::TimeInForce::GTT || !order.expiryPeriod.has_value() || !rests) return;
    if (simulation->proxy() != nullptr && simulation->proxy()->exchangeServiceMode()) return;
    simulation->dispatchMessage(
        simulation->currentTimestamp() + order.expiryPeriod.value(),
        Timestamp{},
        msg.source,
        exchangeName,
        "DISTRIBUTED_EXPIRE_ORDERS",
        MessagePayload::create<DistributedAgentResponsePayload>(
            agentId,
            MessagePayload::create<CancelOrdersPayload>(
                std::vector{taosim::event::Cancellation{orderId}}, order.bookId)));
}

// The late answer in hand while the exchange handles one instruction: the instruction's own, or none, restored on
// every return and while unwinding, so a handler's records are named for the instruction it handles and no other.
class LateAnswerInHand
{
public:
    LateAnswerInHand(
        std::optional<taosim::matching::LateAnswer>& slot, const DistributedAgentResponsePayload& instruction) noexcept
        : m_slot{slot}
        , m_previous{std::exchange(
              slot,
              instruction.lateState
                  ? std::optional{taosim::matching::LateAnswer{instruction.agentId, *instruction.lateState}}
                  : std::nullopt)}
    {}
    ~LateAnswerInHand() noexcept { m_slot = m_previous; }

    LateAnswerInHand(const LateAnswerInHand&) = delete;
    LateAnswerInHand& operator=(const LateAnswerInHand&) = delete;

private:
    std::optional<taosim::matching::LateAnswer>& m_slot;
    std::optional<taosim::matching::LateAnswer> m_previous;
};

// The line names the message by its type and that type's length, and carries none of its content.
void dropDistributedMessage(Timestamp now, const Message& msg, std::string_view reason)
{
    fmt::println(
        "{} | EXCHANGE : DROPPED A MESSAGE OF TYPE '{:.64}' ({} CHARS) : {}",
        now, msg.type, msg.type.size(), reason);
}

}  // namespace

//-------------------------------------------------------------------------

// Every distributed message passes this one check before its handler, and the handlers cast to the
// payloads it accepted. A message is handled by the family its type names exactly. One that carries no
// agent payload, or not the payload its type carries, is dropped. An order, a retrieve or a close must
// name a book the exchange has, and an order or a close must come from an agent whose account holds that
// book; one that does not is answered with its family's error. None of these ends the step.
void MultiBookExchangeAgent::handleDistributedMessage(const Message::Ptr& msg)
{
    using enum DistributedRequest;

    const auto payload = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(msg->payload);
    if (payload == nullptr) {
        return dropDistributedMessage(simulation()->currentTimestamp(), *msg, "no agent payload");
    }
    // A LATE ANSWER'S INSTRUCTION NAMES THE STATE THE ANSWER WAS COMPUTED ON, on the instruction, order and cancel
    // records written for its agent while it is handled (ExchangeSignals) and on the order a close it asks for places
    // (ClearingManager), so the L3 record tells a late answer's records from the others.
    const LateAnswerInHand inHand{m_lateAnswer, *payload};
    const auto request = distributedRequest(msg->type);
    if (!request) {
        return handleDistributedUnknownMessage(msg);
    }
    if (!carriesItsPayload(*request, payload->payload)) {
        return dropDistributedMessage(
            simulation()->currentTimestamp(), *msg, "not the payload its type carries");
    }

    const auto refusal = [&] -> std::optional<OrderErrorCode> {
        const auto bookId = bookNamed(*request, payload->payload);
        if (!bookId) return std::nullopt;
        if (*bookId >= m_books.size()) return OrderErrorCode::CONTRACT_VIOLATION;
        if (*request == RETRIEVE_ORDERS) return std::nullopt;
        if (!accounts().contains(payload->agentId)) return OrderErrorCode::NONEXISTENT_ACCOUNT;
        const auto& account = accounts().at(payload->agentId);
        if (*bookId >= account.holdings().size() || *bookId >= account.activeOrders().size()) {
            return OrderErrorCode::NONEXISTENT_ACCOUNT;
        }
        // A delayed instruction reaches the exchange when its delay ends, so this reads the cap as it stands at
        // execution. The exchange's own orders on the account (a margin call, a stop-loss or take-profit close)
        // reduce a position and pass.
        const bool placement = *request == PLACE_ORDER_LIMIT || *request == REPLACE_ORDER
            || (*request == PLACE_ORDER_MARKET && !msg->type.ends_with("_MC")
                && std::static_pointer_cast<PlaceOrderMarketPayload>(payload->payload)->closeReason == 0);
        if (placement && m_cappedPairs.contains({payload->agentId, *bookId})) {
            return OrderErrorCode::VOLUME_CAP_REACHED;
        }
        return std::nullopt;
    }();
    if (refusal) {
        if (simulation()->m_replayMode && !simulation()->isReplacedAgent(msg->source)) return;
        const auto error =
            MessagePayload::create<ErrorResponsePayload>(std::string{OrderErrorCode2StrView(*refusal)});
        const auto answer = [&] -> MessagePayload::Ptr {
            if (*request == PLACE_ORDER_MARKET) {
                return MessagePayload::create<PlaceOrderMarketErrorResponsePayload>(
                    std::static_pointer_cast<PlaceOrderMarketPayload>(payload->payload), error);
            }
            if (*request == PLACE_ORDER_LIMIT) {
                return MessagePayload::create<PlaceOrderLimitErrorResponsePayload>(
                    std::static_pointer_cast<PlaceOrderLimitPayload>(payload->payload), error);
            }
            if (*request == REPLACE_ORDER) {
                return MessagePayload::create<ReplaceOrderErrorResponsePayload>(
                    std::static_pointer_cast<ReplaceOrderPayload>(payload->payload), error);
            }
            if (*request == CLOSE_POSITIONS) {
                const auto closes = std::static_pointer_cast<ClosePositionsPayload>(payload->payload);
                return MessagePayload::create<ClosePositionsErrorResponsePayload>(
                    closes->closePositions
                        | views::transform([](const ClosePosition& close) { return close.id; })
                        | ranges::to<std::vector>(),
                    closes,
                    error);
            }
            return error;
        }();
        return fastRespondToMessage(
            msg, "ERROR", MessagePayload::create<DistributedAgentResponsePayload>(payload->agentId, answer));
    }

    switch (*request) {
        case PLACE_ORDER_MARKET: return handleDistributedPlaceMarketOrder(msg);
        case PLACE_ORDER_LIMIT: return handleDistributedPlaceLimitOrder(msg);
        case RETRIEVE_ORDERS: return handleDistributedRetrieveOrders(msg);
        case CANCEL_ORDERS: return handleDistributedCancelOrders(msg);
        case CLOSE_POSITIONS: return handleDistributedClosePositions(msg);
        case RESET_AGENT: return handleDistributedAgentReset(msg);
        case REPLACE_ORDER: return handleDistributedReplaceOrder(msg);
    }
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleDistributedAgentReset(const Message::Ptr& msg)
{
    const auto payload = std::static_pointer_cast<DistributedAgentResponsePayload>(msg->payload);
    const auto subPayload = std::static_pointer_cast<ResetAgentsPayload>(payload->payload);

    if (m_replayLog) {
        for (const auto& logger : m_replayEventLoggers) {
            logger->log(msg);
        }
    }

    std::vector<AgentId> valid = {};
    for (AgentId agentId : subPayload->agentIds) {
        if (accounts().contains(agentId)) {
            valid.push_back(agentId);
        } else {
            simulation()->logDebug("{} | RESET AGENTS : AGENT #{} NOT FOUND IN ACCOUNTS.", simulation()->currentTimestamp(), agentId);
        }
    }

    if (valid.empty()) {
        return;
    }

    if (simulation()->m_replayMode) {
        for (auto agentId : valid) {
            auto& acct = accounts().at(agentId);
            for (auto book : m_books) {
                const auto activeOrders = acct.activeOrders().at(book->id());
                uint32_t cancelled = 0;
                for (Order::Ptr order : activeOrders) {
                    auto limitOrder = std::dynamic_pointer_cast<LimitOrder>(order);
                    if (limitOrder == nullptr) {
                        throw taosim::replay::helpers::ReplayError{};
                    }
                    auto cancelRes = book->cancelOrder(limitOrder->id());
                    if (!cancelRes) {
                        throw taosim::replay::helpers::ReplayError{};
                    }
                    const taosim::event::Cancellation cancellation{limitOrder->id()};
                    m_signals.at(book->id())->cancelLog(CancellationWithLogContext(
                        cancellation,
                        std::make_shared<CancellationLogContext>(
                            agentId,
                            book->id(),
                            simulation()->currentTimestamp())));
                    ++cancelled;
                }
                m_signals.at(book->id())->resetLog(AgentResetLogContext(
                    agentId,
                    book->id(),
                    simulation()->currentTimestamp(),
                    cancelled));
            }
        }
        rapidjson::Document json;
        const auto bookIdRange = std::pair{
            simulation()->bookIdCanon(0),
            simulation()->bookIdCanon(m_books.size() - 1)
        };
        const auto balsPath =
            fs::path{boost::erase_last_copy(simulation()->logDir().string(), "-replay")}
                / fmt::format(
                    "Replay-Balances-{}-{}-{}.json",
                    bookIdRange.first,
                    bookIdRange.second,
                    simulation()->currentTimestamp());
        json = taosim::json::loadJson(balsPath);
        for (const auto& member : json.GetObject()) {
            const auto agentId = std::stoi(member.name.GetString());
            auto& acct = accounts().at(agentId);
            const auto& balsJson = member.value;
            for (const auto& balsMember : balsJson.GetObject()) {
                const auto bookIdCanon = std::stoi(balsMember.name.GetString());
                if (!(bookIdRange.first <= bookIdCanon && bookIdCanon <= bookIdRange.second)) {
                    continue;
                }
                const auto bookId = bookIdCanon % m_books.size();
                acct.at(bookId) = taosim::accounting::Balances(taosim::accounting::BalancesDesc{
                    .base = taosim::accounting::Balance{taosim::json::getDecimal(balsMember.value["base"])},
                    .quote = std::make_shared<taosim::accounting::Balance>(
                        taosim::json::getDecimal(balsMember.value["quote"])
                    ),
                    .roundParams = acct.at(bookId).m_roundParams
                });
            }
        }
        const std::unordered_set<AgentId> resetAgentIds{valid.begin(), valid.end()};
        m_clearingManager->feePolicy()->resetHistory(resetAgentIds);
        return;
    }

    std::vector<std::vector<taosim::event::Cancellation>> cancellations;
    for (AgentId agentId : valid) {
        simulation()->logDebug("{} | AGENT #{} : RESET-CANCELS", simulation()->currentTimestamp(), agentId);
        for (BookId bookId = 0; bookId < m_books.size(); ++bookId) {
            simulation()->logDebug("{} | AGENT #{} BOOK {} : RESET-CANCELS", simulation()->currentTimestamp(), agentId, simulation()->bookIdCanon(bookId));
            std::vector<taosim::event::Cancellation> bookCancellations;
            const auto orders = accounts()[agentId].activeOrders()[bookId];
            const auto book = m_books.at(bookId);
            for (Order::Ptr order : orders) {
                if (auto limitOrder = std::dynamic_pointer_cast<LimitOrder>(order)) {
                    simulation()->logDebug("{} | AGENT #{} BOOK {} : START RESET-CANCEL OF ORDER {}", simulation()->currentTimestamp(), agentId, simulation()->bookIdCanon(bookId), limitOrder->id());
                    if (book->cancelOrder(limitOrder->id())) {
                        const taosim::event::Cancellation cancellation{limitOrder->id()};
                        bookCancellations.push_back(cancellation);
                        m_signals.at(bookId)->cancelLog(CancellationWithLogContext(
                            cancellation,
                            std::make_shared<CancellationLogContext>(
                                agentId,
                                bookId,
                                simulation()->currentTimestamp())));
                        simulation()->logDebug("{} | AGENT #{} BOOK {} : END RESET-CANCEL OF ORDER {}", simulation()->currentTimestamp(), agentId, simulation()->bookIdCanon(bookId), limitOrder->id());
                    } else {
                        simulation()->logDebug("{} | AGENT #{} BOOK {} : RESET-CANCEL OF ORDER {} FAILED", simulation()->currentTimestamp(), agentId, simulation()->bookIdCanon(bookId), limitOrder->id());
                    }
                }
            }
            m_signals.at(bookId)->resetLog(AgentResetLogContext(
                agentId,
                bookId,
                simulation()->currentTimestamp(),
                static_cast<uint32_t>(bookCancellations.size())));
            cancellations.push_back(std::move(bookCancellations));
        }
        accounts().reset(agentId);
        m_clearingManager->forgetMarginCallRefusals(agentId);
        simulation()->logDebug("{} | AGENT #{} : RESET-CANCELS DONE", simulation()->currentTimestamp(), agentId);
    }
    simulation()->logDebug("{} | ALL RESET-CANCELS DONE", simulation()->currentTimestamp());

    const std::unordered_set<AgentId> resetAgentIds{valid.begin(), valid.end()};

    m_clearingManager->feePolicy()->resetHistory(resetAgentIds);

    if (simulation()->m_replayMode) return;

    if (m_replayLog) {
        rapidjson::Document json{rapidjson::kObjectType};
        auto& allocator = json.GetAllocator();
        for (auto agentId : valid) {
            const auto& acct = accounts().at(agentId);
            json.AddMember(
                rapidjson::Value{std::to_string(agentId).c_str(), allocator},
                [&] {
                    rapidjson::Value balancesJson{rapidjson::kObjectType};
                    for (const auto& [bookId, bals] : views::enumerate(acct)) {
                        rapidjson::Value balanceJson{rapidjson::kObjectType};
                        balanceJson.AddMember(
                            "base",
                            taosim::json::packedDecimal2json(bals.base.getTotal(), allocator),
                            allocator);
                        balanceJson.AddMember(
                            "quote",
                            taosim::json::packedDecimal2json(bals.quote->getTotal(), allocator),
                            allocator);
                        balancesJson.AddMember(
                            rapidjson::Value{
                                std::to_string(simulation()->bookIdCanon(bookId)).c_str(), allocator},
                            balanceJson,
                            allocator);
                    }
                    return balancesJson;
                }().Move(),
                allocator);
        }
        std::ofstream ofs{
            simulation()->logDir() / fmt::format(
                "Replay-Balances-{}-{}-{}.json",
                simulation()->bookIdCanon(0),
                simulation()->bookIdCanon(m_books.size() - 1),
                simulation()->currentTimestamp())};
        taosim::json::dumpJson(
            json, ofs, taosim::json::FormatOptions{.indent = taosim::json::IndentOptions{}});
    }

    // The counter carries over, so a message queued from here on still breaks an arrival tie behind the
    // messages kept.
    const auto messageIdCounter = simulation()->m_messageQueue.idCounter();
    simulation()->m_messageQueue = taosim::message::MessageQueue{
        simulation()->m_messageQueue.queue().underlying()
            | views::filter([&](const auto& prioMsgWithId) {
                // The queue holds messages of every kind — the cast must stay checked,
                // the null result is what lets non-distributed payloads through.
                const auto distributedPayload =
                    std::dynamic_pointer_cast<DistributedAgentResponsePayload>(
                        prioMsgWithId.pmsg.msg->payload);
                return !(distributedPayload && resetAgentIds.contains(distributedPayload->agentId));
            })
            | ranges::to<std::vector>};
    simulation()->m_messageQueue.idCounter() = messageIdCounter;
    simulation()->logDebug("{} | MESSAGE QUEUE CLEARED", simulation()->currentTimestamp());

    simulation()->fastRespondToMessage(
        msg,
        MessagePayload::create<DistributedAgentResponsePayload>(
            payload->agentId,
            MessagePayload::create<ResetAgentsResponsePayload>(valid, subPayload)));
    simulation()->logDebug("{} | RESET COMPLETE", simulation()->currentTimestamp());
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::setCappedPairs(std::vector<std::pair<AgentId, BookId>> pairs)
{
    m_cappedPairs = std::set<std::pair<AgentId, BookId>>(pairs.begin(), pairs.end());
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleDistributedPlaceMarketOrder(const Message::Ptr& msg)
{
    const auto payload = std::static_pointer_cast<DistributedAgentResponsePayload>(msg->payload);
    const auto subPayload = std::static_pointer_cast<PlaceOrderMarketPayload>(payload->payload);

    const bool isMarginCall = msg->type.ends_with("_MC");
    if (isMarginCall) {
        msg->type = "DISTRIBUTED_PLACE_MARKET_ORDER";
    }
    if (m_replayLog && !isMarginCall) {
        m_replayEventLoggers.at(subPayload->bookId)->log(msg);
    }
    // A miner's own size off the grid is refused, not cut (under offGridOrders="refuse"); a margin call
    // or an SL/TP close, which the engine sizes itself, never is.
    if (!isMarginCall && subPayload->closeReason == 0) {
        if (const auto ec = offGrid(*subPayload)) {
            simulation()->logDebug("Off-grid Market Order Placement by Distributed Agent - {} : {}", *ec, payload);
            if (simulation()->m_replayMode && !simulation()->isReplacedAgent(msg->source)) return;
            return fastRespondToMessage(
                msg,
                "ERROR",
                MessagePayload::create<DistributedAgentResponsePayload>(
                    payload->agentId,
                    MessagePayload::create<PlaceOrderMarketErrorResponsePayload>(
                        subPayload,
                        MessagePayload::create<ErrorResponsePayload>(OrderErrorCode2StrView(*ec).data()))));
        }
    }

    if (simulation()->debug()) {
        const auto& balances = simulation()->exchange()->accounts()[payload->agentId][subPayload->bookId];
        simulation()->logDebug("{} | AGENT #{} BOOK {} : QUOTE : {}  BASE : {}", simulation()->currentTimestamp(), payload->agentId, simulation()->bookIdCanon(subPayload->bookId), *balances.quote, balances.base);
    }
    const auto orderResult = m_clearingManager->handleOrder(
        taosim::matching::MarketOrderDesc{
            .agentId = payload->agentId,
            .payload = subPayload
        });
    if (simulation()->debug()) {
        const auto& balances = simulation()->exchange()->accounts()[payload->agentId][subPayload->bookId];
        simulation()->logDebug("{} | AGENT #{} BOOK {} : QUOTE : {}  BASE : {}", simulation()->currentTimestamp(), payload->agentId, simulation()->bookIdCanon(subPayload->bookId), *balances.quote, balances.base);
    }

    if (orderResult.ec != OrderErrorCode::VALID) {
        if (subPayload->closeReason != 0) {
            const auto& bals =
                simulation()->exchange()->accounts()[payload->agentId][subPayload->bookId];
            fmt::println("{} | SLTP CLOSE {} | AGENT #{} BOOK {} : "
                "placement FAILED ({}) | volume={} freeBase={} freeQuote={}",
                simulation()->currentTimestamp(),
                subPayload->closeReason == 1 ? "SL" : "TP",
                payload->agentId, simulation()->bookIdCanon(subPayload->bookId),
                OrderErrorCode2StrView(orderResult.ec),
                subPayload->volume, bals.base.getFree(), bals.quote->getFree());
        }
        simulation()->logDebug(
            "Invalid Market Order Placement by Distributed Agent - {} : {}",
            orderResult.ec,
            payload);
        if (simulation()->m_replayMode && !simulation()->isReplacedAgent(msg->source)) return;
        // A margin call is retried every step while its position stays called; the agent hears of the
        // refusal once.
        if (const auto* loanId = std::get_if<OrderID>(&subPayload->settleFlag); isMarginCall && loanId
            && !m_clearingManager->firstMarginCallRefusal(payload->agentId, subPayload->bookId, *loanId)) {
            return;
        }
        return fastRespondToMessage(
            msg,
            "ERROR",
            MessagePayload::create<DistributedAgentResponsePayload>(
                payload->agentId,
                MessagePayload::create<PlaceOrderMarketErrorResponsePayload>(
                    subPayload,
                    MessagePayload::create<ErrorResponsePayload>(
                        OrderErrorCode2StrView(orderResult.ec).data()))));
    }

    auto clientCtx = OrderClientContext(
        payload->agentId, subPayload->clientOrderId, subPayload->delegate, subPayload->currency);
    clientCtx.closeReason        = subPayload->closeReason;
    clientCtx.originatingOrderId = subPayload->originatingOrderId;
    const auto order = m_books[subPayload->bookId]->placeMarketOrder(
        std::move(clientCtx),
        msg->arrival,
        orderResult.orderSize,
        subPayload->direction,
        subPayload->leverage,
        subPayload->stpFlag,
        subPayload->settleFlag,
        subPayload->currency,
        subPayload->maxSlippage,
        subPayload->stopLoss,
        subPayload->takeProfit,
        subPayload->placeholder);

    // Gap fix: miner (distributed) market orders fire the subscriber event too.
    notifyMarketOrderSubscribers(order, subPayload->bookId, payload->agentId);

    if (simulation()->m_replayMode && !simulation()->isReplacedAgent(msg->source)) return;

    const auto retSubPayload =
        MessagePayload::create<PlaceOrderMarketResponsePayload>(order->id(), subPayload);

    respondToMessage(
        msg,
        MessagePayload::create<DistributedAgentResponsePayload>(
            payload->agentId,
            MessagePayload::create<PlaceOrderMarketResponsePayload>(order->id(), subPayload)),
        0);
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleDistributedPlaceLimitOrder(const Message::Ptr& msg)
{
    const auto payload = std::static_pointer_cast<DistributedAgentResponsePayload>(msg->payload);
    const auto subPayload = std::static_pointer_cast<PlaceOrderLimitPayload>(payload->payload);

    if (m_replayLog) {
        m_replayEventLoggers.at(subPayload->bookId)->log(msg);
    }
    // A MINER'S PRICE OR SIZE OFF THE GRID IS REFUSED, not cut (under offGridOrders="refuse"). Judged on
    // what the miner sent, before the engine's own adjustment below can move the price off the grid.
    if (const auto ec = offGrid(*subPayload)) {
        simulation()->logDebug("Off-grid Limit Order Placement by Distributed Agent - {} : {}", *ec, payload);
        if (simulation()->m_replayMode && !simulation()->isReplacedAgent(msg->source)) return;
        return fastRespondToMessage(
            msg,
            "ERROR",
            MessagePayload::create<DistributedAgentResponsePayload>(
                payload->agentId,
                MessagePayload::create<PlaceOrderLimitErrorResponsePayload>(
                    subPayload,
                    MessagePayload::create<ErrorResponsePayload>(OrderErrorCode2StrView(*ec).data()))));
    }
    if (simulation()->shouldAdjustLimitPrice(msg)) {
        const auto now = simulation()->currentTimestamp();
        auto it = simulation()->timestampToMidPrice().find(now);
        const auto prevailingMidPrice = m_books[subPayload->bookId]->midPrice();
        if (it != simulation()->timestampToMidPrice().end() && it->second > 0_dec && prevailingMidPrice > 0_dec) {
            subPayload->price = subPayload->price / it->second * prevailingMidPrice;
        }
    }

    if (simulation()->debug()) {
        const auto& balances = simulation()->exchange()->accounts()[payload->agentId][subPayload->bookId];
        simulation()->logDebug("{} | AGENT #{} BOOK {} : QUOTE : {}  BASE : {}", simulation()->currentTimestamp(), payload->agentId, simulation()->bookIdCanon(subPayload->bookId), *balances.quote, balances.base);
    }
    const auto orderResult = m_clearingManager->handleOrder(
        taosim::matching::LimitOrderDesc{
            .agentId = payload->agentId,
            .payload = subPayload
        });
    if (simulation()->debug()) {
        const auto& balances = simulation()->exchange()->accounts()[payload->agentId][subPayload->bookId];
        simulation()->logDebug("{} | AGENT #{} BOOK {} : QUOTE : {}  BASE : {}", simulation()->currentTimestamp(), payload->agentId, simulation()->bookIdCanon(subPayload->bookId), *balances.quote, balances.base);
    }

    if (orderResult.ec != OrderErrorCode::VALID) {
        simulation()->logDebug(
            "Invalid Limit Order Placement by Distributed Agent - {} : {}",
            orderResult.ec,
            payload);
        if (simulation()->m_replayMode  && !simulation()->isReplacedAgent(msg->source)) return;
        return fastRespondToMessage(
            msg,
            "ERROR",
            MessagePayload::create<DistributedAgentResponsePayload>(
                payload->agentId,
                MessagePayload::create<PlaceOrderLimitErrorResponsePayload>(
                    subPayload,
                    MessagePayload::create<ErrorResponsePayload>(
                        OrderErrorCode2StrView(orderResult.ec).data()))));
    }

    auto limitCtx = OrderClientContext(
        payload->agentId, subPayload->clientOrderId, subPayload->delegate, subPayload->currency);
    limitCtx.allowPartial = subPayload->allowPartial;
    const auto order = m_books[subPayload->bookId]->placeLimitOrder(
        std::move(limitCtx),
        msg->arrival,
        orderResult.orderSize,
        subPayload->direction,
        subPayload->price,
        subPayload->leverage,
        subPayload->stpFlag,
        subPayload->settleFlag,
        subPayload->postOnly,
        subPayload->timeInForce,
        subPayload->expiryPeriod,
        subPayload->currency,
        subPayload->stopLoss,
        subPayload->takeProfit,
        subPayload->placeholder);

    // Miner (distributed) limit orders fire the same subscriber event as local ones so
    // subscribers see both origins; isRemote=true also reaches miner-only subscribers.
    notifyLimitOrderSubscribers(order, subPayload->bookId, payload->agentId, true);

    if (simulation()->m_replayMode && !simulation()->isReplacedAgent(msg->source)) return;

    const auto retSubPayload =
        MessagePayload::create<PlaceOrderLimitResponsePayload>(order->id(), subPayload);

    respondToMessage(
        msg,
        MessagePayload::create<DistributedAgentResponsePayload>(
            payload->agentId,
            MessagePayload::create<PlaceOrderLimitResponsePayload>(order->id(), subPayload)),
        0);

    queueExpiry(
        simulation(), name(), *msg, payload->agentId, *subPayload, order->id(),
        m_books[subPayload->bookId]->getOrder(order->id()).has_value());
}

//-------------------------------------------------------------------------

// A miner's replace of its resting limit order: the order is cancelled and its replacement placed in
// one step, or nothing moves. The replacement is checked before anything moves, with the old order counted free; a
// refusal is one ERROR_RESPONSE_DISTRIBUTED_REPLACE_ORDER and leaves the old order resting where it was. A success is
// told as the cancel of the old order, then the placement of the replacement, which goes to the back of its level.
void MultiBookExchangeAgent::handleDistributedReplaceOrder(const Message::Ptr& msg)
{
    const auto payload = std::static_pointer_cast<DistributedAgentResponsePayload>(msg->payload);
    const auto replace = std::static_pointer_cast<ReplaceOrderPayload>(payload->payload);
    const auto replacement = replace->replacement;
    const auto bookId = replacement->bookId;
    const auto& book = m_books[bookId];
    const bool answers = !simulation()->m_replayMode || simulation()->isReplacedAgent(msg->source);

    const auto refuse = [&](std::string_view reason) {
        simulation()->logDebug("Refused Replace by Distributed Agent - {} : {}", reason, payload);
        if (!answers) return;
        fastRespondToMessage(
            msg,
            "ERROR",
            MessagePayload::create<DistributedAgentResponsePayload>(
                payload->agentId,
                MessagePayload::create<ReplaceOrderErrorResponsePayload>(
                    replace, MessagePayload::create<ErrorResponsePayload>(std::string{reason}))));
    };
    const auto refuseFor = [&](OrderErrorCode ec) { refuse(OrderErrorCode2StrView(ec)); };

    const auto old = book->getOrder(replace->orderId);
    const auto ctxIt = book->orderToClientInfo().find(replace->orderId);
    if (!old || ctxIt == book->orderToClientInfo().end() || ctxIt->second.agentId != payload->agentId) {
        return refuseFor(OrderErrorCode::ORDER_NOT_FOUND);
    }
    // A FILLED ORDER IS STILL FOUND until the step's end clears it, at volume 0; its replace would cancel nothing and
    // still place the replacement.
    if ((*old)->volume() == 0_dec) {
        return refuseFor(OrderErrorCode::ALREADY_FILLED);
    }
    if ((*old)->direction() != replacement->direction) {
        return refuseFor(OrderErrorCode::REPLACE_MISMATCH);
    }
    if (replacement->leverage != 0_dec) {
        return refuseFor(OrderErrorCode::INVALID_LEVERAGE);
    }
    if (replacement->stopLoss.has_value() || replacement->takeProfit.has_value()) {
        return refuseFor(OrderErrorCode::CONTRACT_VIOLATION);
    }
    // The replacement is the old order's: its delegate and its loan settlement are carried, not sent.
    replacement->delegate = ctxIt->second.delegate;
    replacement->settleFlag = (*old)->settleFlag();
    if (const auto ec = offGrid(*replacement)) {
        return refuseFor(*ec);
    }
    if (simulation()->shouldAdjustLimitPrice(msg)) {
        const auto now = simulation()->currentTimestamp();
        const auto it = simulation()->timestampToMidPrice().find(now);
        const auto prevailingMidPrice = book->midPrice();
        if (it != simulation()->timestampToMidPrice().end() && it->second > 0_dec && prevailingMidPrice > 0_dec) {
            replacement->price = replacement->price / it->second * prevailingMidPrice;
        }
    }

    const taosim::matching::OrderDesc desc =
        taosim::matching::LimitOrderDesc{.agentId = payload->agentId, .payload = replacement};
    const auto validation = [&] {
        taosim::accounting::LiftedOrder lifted{accounts().at(payload->agentId), bookId, *old};
        auto result = m_clearingManager->validateOrder(desc);
        lifted.restore();
        return result;
    }();
    if (!validation.has_value()) {
        return refuseFor(validation.error());
    }

    // The cancel, as a miner's cancel is made, recorded and answered; each names a late answer's state as the replace
    // does, so a replay of the two records them as the run did.
    auto cancelEnvelope = MessagePayload::create<DistributedAgentResponsePayload>(
        payload->agentId,
        MessagePayload::create<CancelOrdersPayload>(std::vector{taosim::event::Cancellation{replace->orderId}}, bookId));
    cancelEnvelope->lateState = payload->lateState;
    auto placementEnvelope = MessagePayload::create<DistributedAgentResponsePayload>(payload->agentId, replacement);
    placementEnvelope->lateState = payload->lateState;
    const auto asCancel = Message::create(
        msg->occurrence, msg->arrival, msg->source, name(), "DISTRIBUTED_CANCEL_ORDERS", std::move(cancelEnvelope));
    const auto asPlacement = Message::create(
        msg->occurrence, msg->arrival, msg->source, name(), "DISTRIBUTED_PLACE_ORDER_LIMIT",
        std::move(placementEnvelope));
    const taosim::event::Cancellation cancellation{replace->orderId, (*old)->volume()};
    // THE CANCEL'S OUTCOME DECIDES, before anything is answered, committed or recorded: a cancel that does not take
    // leaves the old order as it was, and the replace is refused for the cancel's reason.
    if (const auto outcome = book->tryCancelOrder(replace->orderId);
        outcome != taosim::book::Book::CancelOutcome::CANCELLED) {
        return refuse(magic_enum::enum_name(outcome));
    }
    if (m_replayLog) {
        m_replayEventLoggers.at(bookId)->log(asCancel);
        m_replayEventLoggers.at(bookId)->log(asPlacement);
    }
    m_signals[bookId]->cancelLog(CancellationWithLogContext(
        cancellation,
        std::make_shared<CancellationLogContext>(payload->agentId, bookId, simulation()->currentTimestamp())));
    if (answers) {
        respondToMessage(
            asCancel,
            MessagePayload::create<DistributedAgentResponsePayload>(
                payload->agentId,
                MessagePayload::create<CancelOrdersResponsePayload>(
                    std::vector{replace->orderId},
                    MessagePayload::create<CancelOrdersPayload>(std::vector{cancellation}, bookId))));
    }

    // The placement, from the check the replacement passed: the state it was checked against is the state now, the
    // old order's reservation released by its cancel as the check counted it.
    const auto orderResult = m_clearingManager->commitOrder(desc, *validation);
    auto replacementCtx =
        OrderClientContext(payload->agentId, replacement->clientOrderId, replacement->delegate, replacement->currency);
    replacementCtx.allowPartial = replacement->allowPartial;
    const auto order = book->placeLimitOrder(
        std::move(replacementCtx),
        msg->arrival,
        orderResult.orderSize,
        replacement->direction,
        replacement->price,
        replacement->leverage,
        replacement->stpFlag,
        replacement->settleFlag,
        replacement->postOnly,
        replacement->timeInForce,
        replacement->expiryPeriod,
        replacement->currency,
        replacement->stopLoss,
        replacement->takeProfit,
        replacement->placeholder);
    notifyLimitOrderSubscribers(order, bookId, payload->agentId, true);
    if (!answers) return;
    respondToMessage(
        asPlacement,
        MessagePayload::create<DistributedAgentResponsePayload>(
            payload->agentId, MessagePayload::create<PlaceOrderLimitResponsePayload>(order->id(), replacement)),
        0);
    queueExpiry(
        simulation(), name(), *msg, payload->agentId, *replacement, order->id(), book->getOrder(order->id()).has_value());
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleDistributedRetrieveOrders(const Message::Ptr& msg)
{
    const auto payload = std::static_pointer_cast<DistributedAgentResponsePayload>(msg->payload);
    const auto subPayload = std::static_pointer_cast<RetrieveOrdersPayload>(payload->payload);

    const auto book = m_books[subPayload->bookId];

    auto retSubPayload = MessagePayload::create<RetrieveOrdersResponsePayload>();
    for (OrderID id : subPayload->ids) {
        if (auto order = book->getOrder(id)) {
            retSubPayload->orders.push_back(**order);
        }
    }

    respondToMessage(
        msg,
        MessagePayload::create<DistributedAgentResponsePayload>(payload->agentId, retSubPayload),
        0);
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleDistributedCancelOrders(const Message::Ptr& msg)
{
    // A GTT order's expiry is the exchange's own cancel at the order's deadline, scheduled when the order rests. It
    // is answered as a cancel, so the owner learns of the expiry as before; an order already filled or cancelled by
    // its deadline is dropped without a notice, since the owner has had its fill or its cancel,
    // and a 'do not exist' notice for every order long gone would only flood it.
    const bool expiry = msg->type == "DISTRIBUTED_EXPIRE_ORDERS";
    if (expiry) msg->type = "DISTRIBUTED_CANCEL_ORDERS";

    const auto payload = std::static_pointer_cast<DistributedAgentResponsePayload>(msg->payload);
    const auto subPayload = std::static_pointer_cast<CancelOrdersPayload>(payload->payload);

    const auto bookId = subPayload->bookId;

    std::vector<taosim::event::Cancellation> cancellations;
    std::vector<taosim::event::Cancellation> failures;

    std::vector<std::string> reasons;
    if (bookId >= m_books.size()) {
        for (const auto& cancellation : subPayload->cancellations) {
            failures.push_back(cancellation);
            reasons.emplace_back("ORDER_NOT_FOUND");
        }
    }
    else {
        if (m_replayLog) {
            m_replayEventLoggers.at(bookId)->log(msg);
        }

        const auto book = m_books[bookId];
        const auto& order2ctx = book->orderToClientInfo();
        const auto volumeIncrementDecimals = m_config.parameters().volumeIncrementDecimals;
        for (auto cancellation : subPayload->cancellations) {
            // Cut to the lot, as a local agent's cancel is: the book cuts at the finest of its decimals, so a cancel
            // of less than the lot was answered as cancelled, left the order off its lot and freed nothing.
            if (cancellation.volume) {
                cancellation.volume = taosim::util::round(*cancellation.volume, volumeIncrementDecimals);
            }
            // Another agent's order is not found, whatever became of it; the book says why its own failed. Its owner is
            // read from the book's record of its departure too: once it had left, the sender was told how it ended.
            const auto owner = [&]() -> std::optional<AgentId> {
                if (const auto ctxIt = order2ctx.find(cancellation.id); ctxIt != order2ctx.end()) {
                    return ctxIt->second.agentId;
                }
                return book->departedOwner(cancellation.id);
            }();
            if (owner && *owner != payload->agentId) {
                failures.push_back(cancellation);
                reasons.emplace_back("ORDER_NOT_FOUND");
                continue;
            }
            if (const auto outcome = book->tryCancelOrder(cancellation.id, cancellation.volume);
                outcome == taosim::book::Book::CancelOutcome::CANCELLED) {
                cancellations.push_back(cancellation);
                // A full cancel by the order's owner, recorded for an embedding host when tracking is on.
                if (m_trackOwnerCancels && !book->getOrder(cancellation.id).has_value()) {
                    m_ownerCancels.emplace_back(bookId, cancellation.id);
                }
                m_signals[bookId]->cancelLog(CancellationWithLogContext(
                    cancellation,
                    std::make_shared<CancellationLogContext>(
                        payload->agentId, bookId, simulation()->currentTimestamp())));
            }
            else {
                failures.push_back(cancellation);
                reasons.emplace_back(magic_enum::enum_name(outcome));
            }
        }
    }

    if (simulation()->m_replayMode && !simulation()->isReplacedAgent(msg->source)) return;

    if (!cancellations.empty()) {        
        std::vector<OrderID> orderIds;
        for (const auto& canc : cancellations) {
            orderIds.push_back(canc.id);
        }
        respondToMessage(
            msg,
            MessagePayload::create<DistributedAgentResponsePayload>(
                payload->agentId,
                MessagePayload::create<CancelOrdersResponsePayload>(
                    std::move(orderIds),
                    MessagePayload::create<CancelOrdersPayload>(
                        std::move(cancellations), bookId)))
            );
    }

    if (!failures.empty() && !expiry) {
        std::vector<OrderID> orderIds = failures
            | views::transform([](const auto& c) { return c.id; })
            | ranges::to<std::vector>();
        std::vector<std::string> told;
        for (size_t k = 0; k < orderIds.size(); ++k) {
            told.push_back(fmt::format("{} {}", orderIds[k], k < reasons.size() ? reasons[k] : "ORDER_NOT_FOUND"));
        }
        auto errorMsg = fmt::format("Cancellations refused: {}.", fmt::join(told, ", "));
        auto retSubPayload = MessagePayload::create<CancelOrdersErrorResponsePayload>(
            std::move(orderIds),
            MessagePayload::create<CancelOrdersPayload>(std::move(failures), bookId), 
            MessagePayload::create<ErrorResponsePayload>(std::move(errorMsg))
        );
        retSubPayload->reasons = std::move(reasons);
        respondToMessage(
            msg,
            "ERROR",
            MessagePayload::create<DistributedAgentResponsePayload>(
                payload->agentId,
                retSubPayload),
            0);
    }
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleDistributedClosePositions(const Message::Ptr& msg)
{
    const auto payload = std::static_pointer_cast<DistributedAgentResponsePayload>(msg->payload);
    const auto subPayload = std::static_pointer_cast<ClosePositionsPayload>(payload->payload);

    if (m_replayLog) {
        m_replayEventLoggers.at(subPayload->bookId)->log(msg);
    }

    const auto bookId = subPayload->bookId;
    const auto book = m_books[bookId];

    std::vector<ClosePosition> closes;
    std::vector<ClosePosition> failures;
    for (const auto& close : subPayload->closePositions) {        
        if (m_clearingManager->handleClosePosition(taosim::matching::ClosePositionDesc{
                .bookId = bookId,
                .agentId = payload->agentId,
                .orderId = close.id,
                .volumeToClose = close.volume
            })
        ) {
            closes.push_back(close);
        }
        else {
            failures.push_back(close);
        }
    }

    if (simulation()->m_replayMode && !simulation()->isReplacedAgent(msg->source)) return;

    if (!closes.empty()) {        
        std::vector<OrderID> orderIds;
        for (const ClosePosition& close : closes) {
            orderIds.push_back(close.id);
        }
        respondToMessage(
            msg,
            MessagePayload::create<DistributedAgentResponsePayload>(
                payload->agentId,
                MessagePayload::create<ClosePositionsResponsePayload>(
                    std::move(orderIds),
                    MessagePayload::create<ClosePositionsPayload>(
                        std::move(closes), bookId)))
            );
    }

    if (!failures.empty()) {
        std::vector<OrderID> orderIds = failures
            | views::transform([](const ClosePosition& c) { return c.id; })
            | ranges::to<std::vector>();
        auto errorMsg = fmt::format("Order IDs {} do not exist.", fmt::join(orderIds, ", "));
        auto retSubPayload = MessagePayload::create<ClosePositionsErrorResponsePayload>(
            std::move(orderIds),
            MessagePayload::create<ClosePositionsPayload>(std::move(failures), bookId), 
            MessagePayload::create<ErrorResponsePayload>(std::move(errorMsg))
        );
        respondToMessage(
            msg,
            "ERROR",
            MessagePayload::create<DistributedAgentResponsePayload>(
                payload->agentId,
                retSubPayload),
            0);
    }
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleDistributedUnknownMessage(const Message::Ptr& msg)
{
    const auto payload = std::static_pointer_cast<DistributedAgentResponsePayload>(msg->payload);

    auto retSubPayload =
        MessagePayload::create<ErrorResponsePayload>(
            fmt::format("Unknown message type: {}", msg->type));
    fastRespondToMessage(
        msg,
        "ERROR",
        MessagePayload::create<DistributedAgentResponsePayload>(
            payload->agentId,
            retSubPayload));
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleLocalMessage(const Message::Ptr& msg)
{
    if (msg->type.starts_with("PLACE_ORDER_MARKET")) {
        handleLocalPlaceMarketOrder(msg);
    }
    else if (msg->type == "PLACE_ORDER_LIMIT") {
        handleLocalPlaceLimitOrder(msg);
    }
    else if (msg->type == "RETRIEVE_ORDERS") {
        handleLocalRetrieveOrders(msg);
    }
    else if (msg->type == "CANCEL_ORDERS" || msg->type == "EXPIRE_ORDERS") {
        handleLocalCancelOrders(msg);
    }
    else if (msg->type == "CLOSE_POSITIONS") {
        handleLocalClosePositions(msg);
    }
    else if (msg->type == "RETRIEVE_L1") {
        handleLocalRetrieveL1(msg);
    }
    else if (msg->type == "RETRIEVE_L1_EXT") {
        handleLocalRetrieveL1Ext(msg);
    }
    else if (msg->type == "RETRIEVE_L2") {
        handleLocalRetrieveL2(msg);
    }
    else if (msg->type == "SUBSCRIBE_EVENT_ORDER_MARKET") {
        handleLocalMarketOrderSubscription(msg);
    }
    else if (msg->type == "SUBSCRIBE_EVENT_ORDER_LIMIT") {
        handleLocalLimitOrderSubscription(msg);
    }
    else if (msg->type == "SUBSCRIBE_EVENT_ORDER_LIMIT_MINER") {
        handleMinerLimitOrderSubscription(msg);
    }
    else if (msg->type == "SUBSCRIBE_EVENT_TRADE") {
        handleLocalTradeSubscription(msg);
    }
    else if (msg->type == "SUBSCRIBE_EVENT_ORDER_TRADE") {
        handleLocalTradeByOrderSubscription(msg);
    }
    else if (msg->type == "SUBSCRIBE_EVENT_TRADE_OWN") {
        handleLocalOwnTradeSubscription(msg);
    }
    else {
        handleLocalUnknownMessage(msg);
    }
}

//-------------------------------------------------------------------------

std::optional<OrderErrorCode> MultiBookExchangeAgent::offGrid(const PlaceOrderLimitPayload& order) const noexcept
{
    const auto& params = m_config.parameters();
    if (!params.refuseOffGrid) return std::nullopt;
    if (taosim::util::round(order.price, params.priceIncrementDecimals) != order.price) {
        return OrderErrorCode::PRICE_INCREMENT_VIOLATED;
    }
    const auto decimals = order.currency == Currency::BASE
        ? params.volumeIncrementDecimals : params.quoteIncrementDecimals;
    if (taosim::util::round(order.volume, decimals) != order.volume) {
        return OrderErrorCode::VOLUME_INCREMENT_VIOLATED;
    }
    return std::nullopt;
}

std::optional<OrderErrorCode> MultiBookExchangeAgent::offGrid(const PlaceOrderMarketPayload& order) const noexcept
{
    const auto& params = m_config.parameters();
    if (!params.refuseOffGrid) return std::nullopt;
    const auto decimals = order.currency == Currency::BASE
        ? params.volumeIncrementDecimals : params.quoteIncrementDecimals;
    if (taosim::util::round(order.volume, decimals) != order.volume) {
        return OrderErrorCode::VOLUME_INCREMENT_VIOLATED;
    }
    return std::nullopt;
}

void MultiBookExchangeAgent::roundOntoGrid(PlaceOrderLimitPayload& order) const noexcept
{
    const auto& params = m_config.parameters();
    if (!params.refuseOffGrid) return;
    order.price = taosim::util::roundNearest(order.price, params.priceIncrementDecimals);
    order.volume = taosim::util::roundNearest(
        order.volume,
        order.currency == Currency::BASE ? params.volumeIncrementDecimals : params.quoteIncrementDecimals);
}

void MultiBookExchangeAgent::roundOntoGrid(PlaceOrderMarketPayload& order) const noexcept
{
    const auto& params = m_config.parameters();
    if (!params.refuseOffGrid) return;
    order.volume = taosim::util::roundNearest(
        order.volume,
        order.currency == Currency::BASE ? params.volumeIncrementDecimals : params.quoteIncrementDecimals);
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleLocalPlaceMarketOrder(const Message::Ptr& msg)
{
    const auto& payload = std::static_pointer_cast<PlaceOrderMarketPayload>(msg->payload);

    const bool isMarginCall = msg->type.ends_with("_MC");
    if (isMarginCall) {
        msg->type = "PLACE_MARKET_ORDER";
    }
    if (m_replayLog && !isMarginCall) {
        m_replayEventLoggers.at(payload->bookId)->log(msg);
    }
    // A background agent's size onto the nearest grid point; never a margin call's or a sweep's, which
    // the engine sizes itself.
    if (!isMarginCall && msg->source != "EXCHANGE") {
        roundOntoGrid(*payload);
    }

    if (simulation()->debug()) {
        auto agentId = accounts().lookupLocalAgentId(msg->source);
        const auto& balances = simulation()->exchange()->accounts()[agentId][payload->bookId];
        simulation()->logDebug("{} | AGENT #{} BOOK {} : QUOTE : {}  BASE : {}", simulation()->currentTimestamp(), agentId, simulation()->bookIdCanon(payload->bookId), *balances.quote, balances.base);
    }
    const auto orderResult = m_clearingManager->handleOrder(
        taosim::matching::MarketOrderDesc{
            .agentId = msg->source,
            .payload = payload
        });
    if (simulation()->debug()) {
        auto agentId = accounts().lookupLocalAgentId(msg->source);
        const auto& balances = simulation()->exchange()->accounts()[agentId][payload->bookId];
        simulation()->logDebug("{} | AGENT #{} BOOK {} : QUOTE : {}  BASE : {}", simulation()->currentTimestamp(), agentId, simulation()->bookIdCanon(payload->bookId), *balances.quote, balances.base);
    }
    
    if (orderResult.ec != OrderErrorCode::VALID) {
        simulation()->logDebug(
            "Invalid Market Order Placement by Local Agent - {} : {}",
            orderResult.ec,
            payload);
        if (simulation()->m_replayMode && !simulation()->isReplacedAgent(msg->source)) return;
        if (const auto* loanId = std::get_if<OrderID>(&payload->settleFlag); isMarginCall && loanId
            && !m_clearingManager->firstMarginCallRefusal(
                accounts().lookupLocalAgentId(msg->source), payload->bookId, *loanId)) {
            return;
        }
        return fastRespondToMessage(
            msg,
            "ERROR",
            MessagePayload::create<PlaceOrderMarketErrorResponsePayload>(
                payload,
                MessagePayload::create<ErrorResponsePayload>(
                    OrderErrorCode2StrView(orderResult.ec).data())));
    }

    // The sweep path arrives here: the order belongs to EXCHANGE, but the payload may name the miner
    // whose instruction caused it. Carry that through so the self-trade guard and the counterparty on
    // the resulting fill can see who actually acted.
    auto sweepCtx = OrderClientContext(
        accounts().lookupLocalAgentId(msg->source), payload->clientOrderId, payload->delegate,
        payload->currency);
    sweepCtx.initiatorAgentId = payload->initiatorAgentId;
    sweepCtx.closeReason = payload->closeReason;
    sweepCtx.originatingOrderId = payload->originatingOrderId;
    const auto order = m_books[payload->bookId]->placeMarketOrder(
        std::move(sweepCtx),
        msg->arrival,
        orderResult.orderSize,
        payload->direction,
        payload->leverage,
        payload->stpFlag,
        payload->settleFlag,
        payload->currency,
        payload->maxSlippage,
        payload->stopLoss,
        payload->takeProfit,
        payload->placeholder);

    notifyMarketOrderSubscribers(order, payload->bookId, accounts().lookupLocalAgentId(msg->source));

    if (simulation()->m_replayMode && !simulation()->isReplacedAgent(msg->source)) return;

    respondToMessage(
        msg,
        MessagePayload::create<PlaceOrderMarketResponsePayload>(order->id(), payload),
        1);
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleLocalPlaceLimitOrder(const Message::Ptr& msg)
{
    const auto& payload = std::static_pointer_cast<PlaceOrderLimitPayload>(msg->payload);

    if (m_replayLog) {
        m_replayEventLoggers.at(payload->bookId)->log(msg);
    }
    if (simulation()->shouldAdjustLimitPrice(msg)) {
        const auto now = simulation()->currentTimestamp();
        auto it = simulation()->timestampToMidPrice().find(now);
        const auto prevailingMidPrice = m_books[payload->bookId]->midPrice();
        if (it != simulation()->timestampToMidPrice().end() && it->second > 0_dec && prevailingMidPrice > 0_dec) {
            payload->price = payload->price / it->second * prevailingMidPrice;
        }
    }
    // A background agent's price and size onto the nearest grid point, after the adjustment above.
    if (msg->source != "EXCHANGE") {
        roundOntoGrid(*payload);
    }

    if (simulation()->debug()) {
        auto agentId = accounts().lookupLocalAgentId(msg->source);
        const auto& balances = simulation()->exchange()->accounts()[agentId][payload->bookId];
        simulation()->logDebug("{} | AGENT #{} BOOK {} : QUOTE : {}  BASE : {}", simulation()->currentTimestamp(), agentId, simulation()->bookIdCanon(payload->bookId), *balances.quote, balances.base);
    }
    const auto orderResult = m_clearingManager->handleOrder(
        taosim::matching::LimitOrderDesc{
            .agentId = msg->source,
            .payload = payload
        });
    if (simulation()->debug()) {
        auto agentId = accounts().lookupLocalAgentId(msg->source);
        const auto& balances = simulation()->exchange()->accounts()[agentId][payload->bookId];
        simulation()->logDebug("{} | AGENT #{} BOOK {} : QUOTE : {}  BASE : {}", simulation()->currentTimestamp(), agentId, simulation()->bookIdCanon(payload->bookId), *balances.quote, balances.base);
    }

    if (orderResult.ec != OrderErrorCode::VALID) {
        simulation()->logDebug(
            "Invalid Limit Order Placement by Local Agent - {} : {}",
            orderResult.ec,
            payload);
        if (simulation()->m_replayMode && !simulation()->isReplacedAgent(msg->source)) return;
        return fastRespondToMessage(
            msg,
            "ERROR",
            MessagePayload::create<PlaceOrderLimitErrorResponsePayload>(
                payload,
                MessagePayload::create<ErrorResponsePayload>(
                    OrderErrorCode2StrView(orderResult.ec).data())));
    }

    const auto order = m_books[payload->bookId]->placeLimitOrder(
        OrderClientContext(
            accounts().lookupLocalAgentId(msg->source), payload->clientOrderId, payload->delegate, payload->currency),
        msg->arrival,
        orderResult.orderSize,
        payload->direction,
        payload->price,
        payload->leverage,
        payload->stpFlag,
        payload->settleFlag,
        payload->postOnly,
        payload->timeInForce,
        payload->expiryPeriod,
        payload->currency,
        payload->stopLoss,
        payload->takeProfit,
        payload->placeholder);

    notifyLimitOrderSubscribers(order, payload->bookId, accounts().lookupLocalAgentId(msg->source), false);

    if (simulation()->m_replayMode && !simulation()->isReplacedAgent(msg->source)) return;

    respondToMessage(
        msg,
        MessagePayload::create<PlaceOrderLimitResponsePayload>(order->id(), payload),
        1);

    // Occurrence at the deadline, delay zero, and only for an order that rests: see the distributed placement
    // handler for why.
    if (payload->timeInForce == taosim::TimeInForce::GTT && payload->expiryPeriod.has_value()
        && m_books[payload->bookId]->getOrder(order->id()).has_value()) {
        simulation()->dispatchMessage(
            simulation()->currentTimestamp() + payload->expiryPeriod.value(),
            Timestamp{},
            msg->source,
            name(),
            "EXPIRE_ORDERS",
            MessagePayload::create<CancelOrdersPayload>(
                std::vector{taosim::event::Cancellation{order->id()}}, payload->bookId));
    }
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleLocalRetrieveOrders(const Message::Ptr& msg)
{
    const auto payload = std::static_pointer_cast<RetrieveOrdersPayload>(msg->payload);

    const auto book = m_books[payload->bookId];

    respondToMessage(
        msg,
        MessagePayload::create<RetrieveOrdersResponsePayload>(
            payload->ids
                | views::transform([&](OrderID id) { return book->getOrder(id); })
                | views::filter([](std::optional<LimitOrder::Ptr> order) { return order.has_value(); })
                | views::transform([](std::optional<LimitOrder::Ptr> order) { return **order; })
                | ranges::to<std::vector>(),
            payload->bookId));
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleLocalCancelOrders(const Message::Ptr& msg)
{
    // A GTT expiry, answered as a cancel and silent on an order already gone: see handleDistributedCancelOrders.
    const bool expiry = msg->type == "EXPIRE_ORDERS";
    if (expiry) msg->type = "CANCEL_ORDERS";

    const auto& payload = std::static_pointer_cast<CancelOrdersPayload>(msg->payload);

    if (m_replayLog) {
        m_replayEventLoggers.at(payload->bookId)->log(msg);
    }

    const auto bookId = payload->bookId;
    const auto book = m_books[bookId];
    const auto agentId = accounts().lookupLocalAgentId(msg->source);
    const auto now = simulation()->currentTimestamp();
    const auto& signal = m_signals.at(bookId);
    const auto volumeIncrementDecimals = m_config.parameters().volumeIncrementDecimals;

    std::vector<taosim::event::Cancellation> cancellations;
    std::vector<taosim::event::Cancellation> failures;
    std::vector<std::string> reasons;
    for (auto& cancellation : payload->cancellations) {
        if (cancellation.volume) {
            cancellation.volume = taosim::util::round(
                cancellation.volume.value(), volumeIncrementDecimals);
        }
        if (const auto outcome = book->tryCancelOrder(cancellation.id, cancellation.volume);
            outcome == taosim::book::Book::CancelOutcome::CANCELLED) {
            cancellations.push_back(cancellation);
            signal->cancelLog(CancellationWithLogContext(
                cancellation,
                std::make_shared<CancellationLogContext>(agentId, bookId, now)));
        }
        else {
            failures.push_back(cancellation);
            reasons.emplace_back(magic_enum::enum_name(outcome));
        }
    }

    if (simulation()->m_replayMode && !simulation()->isReplacedAgent(msg->source)) return;

    if (!cancellations.empty()) {
        // The ids first: built as an argument beside the move below, they were read after it, in the order the
        // compiler chose, and the response named no order.
        auto ids = cancellations
            | views::transform([](const auto& c) { return c.id; })
            | ranges::to<std::vector>();
        respondToMessage(
            msg,
            MessagePayload::create<CancelOrdersResponsePayload>(
                std::move(ids),
                MessagePayload::create<CancelOrdersPayload>(
                    std::move(cancellations), payload->bookId)),
            0);
    }

    if (!failures.empty() && !expiry) {
        std::vector<OrderID> orderIds = failures
            | views::transform([](const auto& c) { return c.id; })
            | ranges::to<std::vector>();
        std::vector<std::string> told;
        for (size_t k = 0; k < orderIds.size(); ++k) {
            told.push_back(fmt::format("{} {}", orderIds[k], k < reasons.size() ? reasons[k] : "ORDER_NOT_FOUND"));
        }
        auto errorMsg = fmt::format("Cancellations refused: {}.", fmt::join(told, ", "));
        auto retSubPayload = MessagePayload::create<CancelOrdersErrorResponsePayload>(
            std::move(orderIds),
            payload,
            MessagePayload::create<ErrorResponsePayload>(std::move(errorMsg))
        );
        retSubPayload->reasons = std::move(reasons);
        respondToMessage(msg, "ERROR", retSubPayload);
    }
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleLocalClosePositions(const Message::Ptr& msg)
{
    const auto& payload = std::static_pointer_cast<ClosePositionsPayload>(msg->payload);

    if (m_replayLog) {
        m_replayEventLoggers.at(payload->bookId)->log(msg);
    }

    const auto bookId = payload->bookId;
    const auto book = m_books[bookId];
    const auto agentId = accounts().lookupLocalAgentId(msg->source);

    std::vector<ClosePosition> closes;
    std::vector<ClosePosition> failures;
    for (const auto& close : payload->closePositions) {
        const auto res = m_clearingManager->handleClosePosition(taosim::matching::ClosePositionDesc{
            .bookId = bookId,
            .agentId = agentId,
            .orderId = close.id,
            .volumeToClose = close.volume
        });
        if (res) {
            closes.push_back(close);
        } else {
            failures.push_back(close);
        }
    }

    if (simulation()->m_replayMode && !simulation()->isReplacedAgent(msg->source)) return;

    if (!closes.empty()) {
        // The ids first, as in handleLocalCancelOrders.
        auto ids = closes
            | views::transform([](const ClosePosition& c) { return c.id; })
            | ranges::to<std::vector>();
        respondToMessage(
            msg,
            MessagePayload::create<ClosePositionsResponsePayload>(
                std::move(ids),
                MessagePayload::create<ClosePositionsPayload>(
                    std::move(closes), bookId)),
            0);
    }

    if (!failures.empty()) {
        std::vector<OrderID> orderIds = failures
            | views::transform([](const ClosePosition& c) { return c.id; })
            | ranges::to<std::vector>();
        auto errorMsg = fmt::format("Order IDs {} do not exist.", fmt::join(orderIds, ", "));
        auto retSubPayload = MessagePayload::create<ClosePositionsErrorResponsePayload>(
            std::move(orderIds),
            payload,
            MessagePayload::create<ErrorResponsePayload>(std::move(errorMsg))
        );
        respondToMessage(msg, "ERROR", retSubPayload);
    }
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleLocalRetrieveL1(const Message::Ptr&  msg)
{
    const auto payload = std::static_pointer_cast<RetrieveL1Payload>(msg->payload);

    const auto top = m_statsHub->l1(payload->bookId);

    simulation()->dispatchMessage(
        simulation()->currentTimestamp(),
        1,
        name(),
        msg->source,
        "RESPONSE_RETRIEVE_L1",
        MessagePayload::create<RetrieveL1ResponsePayload>(
            simulation()->currentTimestamp(),
            top.bestAskPrice,
            top.bestAskVolume,
            top.askTotalVolume,
            top.bestBidPrice,
            top.bestBidVolume,
            top.bidTotalVolume,
            payload->bookId));
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleLocalRetrieveL1Ext(const Message::Ptr&  msg)
{
    const auto payload = std::dynamic_pointer_cast<RetrieveL1ExtPayload>(msg->payload);

    const auto top = m_statsHub->l1(payload->bookId);

    simulation()->dispatchMessage(
        simulation()->currentTimestamp(),
        1,
        name(),
        msg->source,
        "RESPONSE_RETRIEVE_L1_EXT",
        MessagePayload::create<RetrieveL1ExtResponsePayload>(
            simulation()->currentTimestamp(),
            top.bestAskPrice,
            top.bestAskVolume,
            top.askTotalVolume,
            top.bestBidPrice,
            top.bestBidVolume,
            top.bidTotalVolume,
            m_statsHub->tradeStats(payload->bookId),
            payload->bookId));
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleLocalRetrieveL2(const Message::Ptr& msg)
{
    const auto payload = std::static_pointer_cast<RetrieveL2Payload>(msg->payload);

    const auto book = m_books[payload->bookId];

    respondToMessage(
        msg,
        MessagePayload::create<RetrieveL2ResponsePayload>(
            simulation()->currentTimestamp(),
            book->buyQueue()
            | views::reverse
            | views::take(payload->depth)
            | views::transform([](const auto& level) -> BookLevel {
                return {
                    .price = level.price(),
                    .quantity = level.volume()
                };
            })
            | ranges::to<std::vector>,
            book->sellQueue()
            | views::take(payload->depth)
            | views::transform([](const auto& level) -> BookLevel {
                return {
                    .price = level.price(),
                    .quantity = level.volume()
                };
            })
            | ranges::to<std::vector>,
            book->id()));
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleLocalMarketOrderSubscription(const Message::Ptr& msg)
{
    const auto& sub = msg->source;

    if (!m_localMarketOrderSubscribers.add(sub)) {
        return fastRespondToMessage(
            msg,
            "ERROR",
            MessagePayload::create<ErrorResponsePayload>(
                fmt::format("Agent {} is already subscribed to market order events", sub)));
    }

    fastRespondToMessage(
        msg,
        MessagePayload::create<SuccessResponsePayload>(
            fmt::format("Agent {} subscribed successfully to market order events", sub)));
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleLocalLimitOrderSubscription(const Message::Ptr& msg)
{
    const auto& sub = msg->source;

    if (!m_localLimitOrderSubscribers.add(sub)) {
        return fastRespondToMessage(
            msg,
            "ERROR",
            MessagePayload::create<ErrorResponsePayload>(
                fmt::format("Agent {} is already subscribed to limit order events", sub)));
    }

    fastRespondToMessage(
        msg,
        MessagePayload::create<SuccessResponsePayload>(
            fmt::format("Agent {} subscribed successfully to limit order events", sub)));
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleMinerLimitOrderSubscription(const Message::Ptr& msg)
{
    const auto& sub = msg->source;

    if (!m_minerLimitOrderSubscribers.add(sub)) {
        return fastRespondToMessage(
            msg,
            "ERROR",
            MessagePayload::create<ErrorResponsePayload>(
                fmt::format("Agent {} is already subscribed to miner limit order events", sub)));
    }

    fastRespondToMessage(
        msg,
        MessagePayload::create<SuccessResponsePayload>(
            fmt::format("Agent {} subscribed successfully to miner limit order events", sub)));
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleLocalTradeSubscription(const Message::Ptr& msg)
{
    const auto& sub = msg->source;

    if (!m_localTradeSubscribers.add(sub)) {
        return fastRespondToMessage(
            msg,
            "ERROR",
            MessagePayload::create<ErrorResponsePayload>(
                fmt::format("Agent {} is already subscribed to trade events", sub)));
    }

    fastRespondToMessage(
        msg,
        MessagePayload::create<SuccessResponsePayload>(
            fmt::format("Agent {} subscribed successfully to trade events", sub)));
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleLocalTradeByOrderSubscription(const Message::Ptr& msg)
{
    const auto& sub = msg->source;
    auto pptr = std::static_pointer_cast<SubscribeEventTradeByOrderPayload>(msg->payload);
    const auto orderId = pptr->id;

    if (!m_localTradeByOrderSubscribers[orderId].add(sub)) {
        return fastRespondToMessage(
            msg,
            "ERROR",
            MessagePayload::create<ErrorResponsePayload>(fmt::format(
                "Agent {} is already subscribed to trade events for order {}", sub, orderId)));
    }

    fastRespondToMessage(
        msg,
        MessagePayload::create<SuccessResponsePayload>(fmt::format(
            "Agent {} subscribed successfully to trade events for order {}", sub, orderId)));
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleLocalOwnTradeSubscription(const Message::Ptr&  msg)
{
    const auto& sub = msg->source;

    if (!m_localOwnTradeSubscribers.add(sub)) {
        return fastRespondToMessage(
            msg,
            "ERROR",
            MessagePayload::create<ErrorResponsePayload>(
                fmt::format("Agent {} is already subscribed to own trade events", sub)));
    }

    fastRespondToMessage(
        msg,
        MessagePayload::create<SuccessResponsePayload>(
            fmt::format("Agent {} subscribed successfully to own trade events", sub)));
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::handleLocalUnknownMessage(const Message::Ptr&  msg)
{
    if (msg->source == name()) { return; }
    fastRespondToMessage(
        msg,
        "ERROR",
        MessagePayload::create<ErrorResponsePayload>(fmt::format(
            "Unknown message type: {}",
            msg->type)));
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::notifyMarketOrderSubscribers(
    const MarketOrder::Ptr& marketOrder, BookId bookId, AgentId agentId)
{
    const Timestamp now = simulation()->currentTimestamp();

    auto subs = m_localMarketOrderSubscribers
        | views::filter([&](auto&& sub) {
            if (!simulation()->m_replayMode) return true;
            return simulation()->isReplacedAgent(sub);
        });

    for (const auto& sub : subs) {
        simulation()->dispatchMessage(
            now,
            1,
            name(),
            sub,
            "EVENT_ORDER_MARKET",
            MessagePayload::create<EventOrderMarketPayload>(*marketOrder, bookId, agentId));
    }
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::notifyLimitOrderSubscribers(
    const LimitOrder::Ptr& limitOrder, BookId bookId, AgentId agentId, bool isRemote)
{
    const Timestamp now = simulation()->currentTimestamp();

    auto dispatch = [&](auto&& registry) {
        auto subs = registry
            | views::filter([&](auto&& sub) {
                if (!simulation()->m_replayMode) return true;
                return simulation()->isReplacedAgent(sub);
            });
        for (const auto& sub : subs) {
            simulation()->dispatchMessage(
                now,
                0,  // deliver at the order's rest timestamp so a reactive subscriber can
                    // act before any later-delay order in the same batch (intra-round intercept)
                name(),
                sub,
                "EVENT_ORDER_LIMIT",
                MessagePayload::create<EventOrderLimitPayload>(*limitOrder, bookId, agentId));
        }
    };

    // "all" subscribers see every order (local + miner) and distinguish origin via
    // agentId; miner-only subscribers are dispatched solely for remote orders so they
    // never pay the per-background-order dispatch cost.
    dispatch(m_localLimitOrderSubscribers);
    if (isRemote) dispatch(m_minerLimitOrderSubscribers);
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::notifyTradeSubscribers(const TradeWithLogContext::Ptr& tradeWithCtx)
{
    const Timestamp now = simulation()->currentTimestamp();
    // The trade happens exactly on the receipt of the aggressing order, no processing
    // delay there; the processing delay only kicks in sending out a response and events
    // related to the matching.
    tradeWithCtx->trade->setTimestamp(now);

    auto subs = m_localTradeSubscribers
        | views::filter([&](auto&& sub) {
            if (!simulation()->m_replayMode) return true;
            return simulation()->isReplacedAgent(sub);
        });

    for (const auto& sub : subs) {
        simulation()->dispatchMessage(
            now,
            Timestamp{},
            name(),
            sub,
            "EVENT_TRADE",
            MessagePayload::create<EventTradePayload>(
                *(tradeWithCtx->trade),
                *(tradeWithCtx->logContext),
                tradeWithCtx->logContext->bookId));
    }

    // Own-fill delivery. A party to the trade is notified whether it was the aggressor
    // (the fill precedes its own placement response) or the resting side (the fill
    // arrives whenever a counterparty does), which the by-order route below cannot do
    // since that subscription is only established after matching. Remote agents are
    // served by the DISTRIBUTED_PROXY_AGENT fan-out in tradeCallback instead.
    const auto& tradeCtx = *tradeWithCtx->logContext;
    auto notifyOwn = [&](AgentId agentId) {
        if (agentId >= AgentId{}) return;
        const auto& idMap = accounts().idBimap().right;
        const auto it = idMap.find(agentId);
        if (it == idMap.end()) return;
        const LocalAgentId& sub = it->second;
        if (!m_localOwnTradeSubscribers.contains(sub)) return;
        // Already served above; a subscriber of both feeds must not net the fill twice.
        if (m_localTradeSubscribers.contains(sub)) return;
        if (simulation()->m_replayMode && !simulation()->isReplacedAgent(sub)) return;
        simulation()->dispatchMessage(
            now,
            Timestamp{},
            name(),
            sub,
            "EVENT_TRADE",
            MessagePayload::create<EventTradePayload>(
                *(tradeWithCtx->trade), tradeCtx, tradeCtx.bookId));
    };
    notifyOwn(tradeCtx.aggressingAgentId);
    // Self-match: deliver once. Consumers net both legs out of a single message, so a
    // second delivery would double-count.
    if (tradeCtx.restingAgentId != tradeCtx.aggressingAgentId) {
        notifyOwn(tradeCtx.restingAgentId);
    }

    notifyTradeSubscribersByOrderID(tradeWithCtx, tradeWithCtx->trade->aggressingOrderID());
    notifyTradeSubscribersByOrderID(tradeWithCtx, tradeWithCtx->trade->restingOrderID());
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::notifyTradeSubscribersByOrderID(
    const TradeWithLogContext::Ptr& tradeWithCtx, OrderID orderId)
{
    auto it = m_localTradeByOrderSubscribers.find(orderId);
    if (it == m_localTradeByOrderSubscribers.end()) return;

    auto subs = it->second
        | views::filter([&](auto&& sub) {
            if (!simulation()->m_replayMode) return true;
            return simulation()->isReplacedAgent(sub);
        });

    const Timestamp now = simulation()->currentTimestamp();

    for (const auto& sub : subs) {
        simulation()->dispatchMessage(
            now,
            1,
            name(),
            sub,
            "EVENT_TRADE",
            MessagePayload::create<EventTradePayload>(
                *(tradeWithCtx->trade),
                *(tradeWithCtx->logContext),
                tradeWithCtx->logContext->bookId));
    }
}

//-------------------------------------------------------------------------

bool MultiBookExchangeAgent::accountInFull(AgentId agentId) const noexcept
{
    return !m_dirtyAccountsOnly
        || m_fullAccountsRequested
        || (m_fullAccountsEvery != 0
            && (static_cast<uint64_t>(agentId) + m_accountsDeliveries) % m_fullAccountsEvery == 0);
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::markDirty(taosim::accounting::Account& account, BookId bookId) noexcept
{
    if (sharedQuoteBalances()) {
        account.markAllDirty();
    } else {
        account.markDirty(bookId);
    }
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::accountsDelivered()
{
    if (!m_dirtyAccountsOnly) return;
    for ([[maybe_unused]] auto& [_, account] : accounts()) {
        account.markClean();
    }
    ++m_accountsDeliveries;
    m_fullAccountsRequested = false;
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::orderCallback(Order::Ptr order, OrderContext ctx)
{
    auto& account = accounts()[ctx.agentId];
    account.activeOrders()[ctx.bookId].insert(order);
    markDirty(account, ctx.bookId);

    // Snapshot SL/TP info into the container's side store at creation
    // time. This covers aggressing market / marketable-limit orders that
    // the book never retains, as well as resting limit orders. Looked up
    // by orderId on each subsequent fill in tradeCallback.
    if (order->hasSLTP()) {
        m_sltpContainer.onOrderCreated({
            .orderId = order->id(),
            .bookId = ctx.bookId,
            .agentId = ctx.agentId,
            .clientCtx = OrderClientContext{
                ctx.agentId, ctx.clientOrderId, {}, order->currency()},
            .originatingSide = order->direction(),
            .volume = order->volume(),
            .leverage = order->leverage(),
            .currency = order->currency(),
            .stopLoss = order->stopLoss(),
            .takeProfit = order->takeProfit(),
            .placeholder = order->placeholder()
        });
    }
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::orderLogCallback(Order::Ptr order, OrderContext ctx)
{
    if (order->totalVolume() == 0_dec) return;
    m_L3Record.at(ctx.bookId).push(taosim::event::OrderEvent(order, ctx));
    // The probe: the push above demonstrably lands (retainFrom counts it every batch) while the relay
    // slot inside ExchangeSignals never fires, so the emit below is either not reached or reaches a
    // signal with no slots. This reports which, once, including how many slots the signal actually has.
    m_signals.at(ctx.bookId)->orderLog(OrderWithLogContext(
        order, std::make_shared<OrderLogContext>(ctx.agentId, ctx.bookId)));
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::instructionLogCallback(
    const taosim::matching::OrderDesc& orderDesc, OrderID orderId)
{
    std::visit([&](auto&& desc) {
        const auto& agentId = desc.agentId;
        const auto& payload = desc.payload;

        m_signals[payload->bookId]->instructionLog(
            taosim::InstructionLogContext(
                std::visit([this](auto&& agId) -> AgentId {
                    if constexpr (std::same_as<std::remove_cvref_t<decltype(agId)>, LocalAgentId>) {
                        return accounts().lookupLocalAgentId(agId);
                    } else {
                        return agId;
                    }
                }, agentId),
                orderId,
                payload));

    }, orderDesc);
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::tradeCallback(Trade::Ptr trade, BookId bookId)
{
    const auto restingOrderId = trade->restingOrderID();
    const auto aggressingOrderId = trade->aggressingOrderID();

    const auto& book = m_books.at(bookId);

    const auto restingClientInfo = book->orderToClientInfo().at(restingOrderId);
    const auto aggressiveClientInfo = book->orderToClientInfo().at(aggressingOrderId);

    const auto [fees, settlement] = m_clearingManager->handleTrade(taosim::matching::TradeDesc{
        .bookId = bookId,
        .restingAgentId = restingClientInfo.agentId,
        .aggressingAgentId = aggressiveClientInfo.agentId,
        .trade = trade
    });

    auto tradeCtx = TradeContext(
        bookId, aggressiveClientInfo.agentId, restingClientInfo.agentId, fees, settlement);
    tradeCtx.initiatorAgentId             = aggressiveClientInfo.initiatorAgentId;
    tradeCtx.aggressingCloseReason        = aggressiveClientInfo.closeReason;
    tradeCtx.aggressingOriginatingOrderId = aggressiveClientInfo.originatingOrderId;
    m_L3Record.at(bookId).push(taosim::event::TradeEvent(trade, std::move(tradeCtx)));

    auto logCtx = std::make_shared<TradeLogContext>(
        aggressiveClientInfo.agentId, restingClientInfo.agentId, bookId, fees, settlement);
    logCtx->initiatorAgentId = aggressiveClientInfo.initiatorAgentId;
    logCtx->aggressingCloseReason        = aggressiveClientInfo.closeReason;
    logCtx->aggressingOriginatingOrderId = aggressiveClientInfo.originatingOrderId;
    auto tradeWithCtx = std::make_shared<TradeWithLogContext>(trade, logCtx);

    if (!simulation()->m_replayMode) {
        const Timestamp now = simulation()->currentTimestamp();
        struct ClientInfoWithOrderId { OrderClientContext ctx; OrderID orderId{}; };
        const std::array<ClientInfoWithOrderId, 2> clientInfosWithOrderId{{
            {.ctx = restingClientInfo, .orderId = restingOrderId},
            {.ctx = aggressiveClientInfo, .orderId = aggressingOrderId}
        }};
        for (const auto& [ctx, orderId] : clientInfosWithOrderId) {
            const bool isLocalAgent = ctx.agentId < AgentId{};
            if (isLocalAgent) { continue; }
            simulation()->dispatchMessage(
                now,
                Timestamp{},
                name(),
                "DISTRIBUTED_PROXY_AGENT",
                "EVENT_TRADE",
                MessagePayload::create<DistributedAgentResponsePayload>(
                    ctx.agentId,
                    MessagePayload::create<EventTradePayload>(
                        *trade,
                        *tradeWithCtx->logContext,
                        bookId,
                        ctx.clientOrderId,
                        ctx.delegate,
                        ctx.currency,
                        ctx.agentId == restingClientInfo.agentId
                    )));
        }
    }

    // Forward both sides of the fill to the SL/TP container. The container
    // walks each agent's per-side FIFO unconditionally (so unflagged
    // counter-trades still drain prior coverage), and only produces new
    // triggers for the portion that grows the position on a flagged order.
    const auto aggressingSide = trade->direction();
    const auto restingSide = aggressingSide == OrderDirection::BUY
        ? OrderDirection::SELL
        : OrderDirection::BUY;
    // A stop-loss or take-profit close names the position order it was spawned for, so its fill drains that order's
    // fired slot.
    const auto closes = [](const OrderClientContext& info) -> std::optional<OrderID> {
        return info.closeReason != 0 ? std::optional{info.originatingOrderId} : std::nullopt;
    };
    struct Side { OrderID orderId; AgentId agentId; OrderDirection side; std::optional<OrderID> closes; };
    const std::array<Side, 2> sides{{
        {.orderId = restingOrderId, .agentId = restingClientInfo.agentId, .side = restingSide,
         .closes = closes(restingClientInfo)},
        {.orderId = aggressingOrderId, .agentId = aggressiveClientInfo.agentId, .side = aggressingSide,
         .closes = closes(aggressiveClientInfo)}
    }};
    for (const auto& s : sides) {
        m_sltpContainer.onOrderTrade({
            .bookId = bookId,
            .originatingOrderId = s.orderId,
            .agentId = s.agentId,
            .side = s.side,
            .fillPrice = trade->price(),
            .filledVolume = trade->volume(),
            .closes = s.closes
        });
    }

    m_signals[bookId]->tradeLog(*tradeWithCtx);
    m_signals[bookId]->feeLog(
        m_clearingManager->feePolicy(), 
        taosim::FeeLogEvent{
            .bookId = bookId,
            .restingAgentId = restingClientInfo.agentId,
            .aggressingAgentId = aggressiveClientInfo.agentId,
            .fees = fees,
            .price = trade->price(),
            .volume = trade->volume(),
            .restingRatio = m_clearingManager->feePolicy()->makerTakerRatio(bookId, restingClientInfo.agentId),
            .aggressingRatio = m_clearingManager->feePolicy()->makerTakerRatio(bookId, aggressiveClientInfo.agentId)
        }   
    );

    notifyTradeSubscribers(tradeWithCtx);
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::unregisterLimitOrderCallback(LimitOrder::Ptr limitOrder, BookId bookId)
{
    const OrderID orderId = limitOrder->id();
    const AgentId agentId = m_books[bookId]->orderToClientInfo().at(orderId).agentId;

    auto& account = accounts().at(agentId);
    markDirty(account, bookId);
    taosim::accounting::Balances& balances = account.at(bookId);
    const auto freed = [&] -> taosim::accounting::ReservationAmounts {
        if (balances.canFree(orderId)){
            if (limitOrder->direction() == OrderDirection::BUY) {
                simulation()->logDebug("FREEING RESERVATION OF {} BASE + {} QUOTE for BUY order #{}", 
                    balances.base.getReservation(orderId).value_or(0_dec), balances.quote->getReservation(orderId).value_or(0_dec), orderId);
            } else {
                simulation()->logDebug("FREEING RESERVATION OF {} BASE + {} QUOTE for SELL order #{}", 
                    balances.base.getReservation(orderId).value_or(0_dec), balances.quote->getReservation(orderId).value_or(0_dec), orderId);
            }
            return balances.freeReservation(orderId, limitOrder->price(),
                    m_books[bookId]->bestBid(), m_books[bookId]->bestAsk(), limitOrder->direction(), 
                    simulation()->bookIdCanon(bookId));
        }
        return {};
    }();

    account.activeOrders()[bookId].erase(limitOrder);

    if (limitOrder->volume() > 0_dec) {
        simulation()->logDebug(
            "{} | AGENT #{} BOOK {} : UNREGISTERED {} ORDER #{} ({}@{}) (FREED {} BASE + {} QUOTE) | RESERVED_QUOTE={} | RESERVED_BASE={}",
            simulation()->currentTimestamp(),
            agentId,
            simulation()->bookIdCanon(bookId),
            limitOrder->direction() == OrderDirection::BUY ? "BUY" : "SELL",
            orderId,
            limitOrder->leverage() > 0_dec ? fmt::format("{}x{}",1_dec + limitOrder->leverage(),limitOrder->volume()) : fmt::format("{}",limitOrder->volume()),
            limitOrder->price(),
            freed.base, freed.quote,
            balances.quote->getReserved(),
            balances.base.getReserved());
    }

    if (balances.quote->getReserved() < 0_dec) {
        throw std::runtime_error(fmt::format(
            "{} | AGENT #{} BOOK {} | {}: Reserved quote balance {} < 0 after unregistering order #{}", 
            simulation()->currentTimestamp(),
            agentId,
            simulation()->bookIdCanon(bookId), std::source_location::current().function_name(),
            balances.quote->getReserved(), agentId, orderId));
    }
    // Residual-reservation diagnostic (debug-gated). The quote balance may be shared
    // across the agent's books (multi-asset portfolio), so it is genuinely idle only when
    // the agent has NO active orders in ANY of its books — a per-book check would flag the
    // reserved amount that legitimately backs sibling-book orders. Base is always per-book.
    const auto bookIdCanon = simulation()->bookIdCanon(bookId);
    const bool quoteIdle = sharedQuoteBalances()
        ? ranges::all_of(account.activeOrders(), [](const auto& orders) { return orders.empty(); })
        : account.activeOrders()[bookId].empty();
    if (quoteIdle && balances.quote->getReserved() > 0_dec) {
        for (const auto& [resOrderId, resAmount] : balances.quote->getReservations()) {
            simulation()->logDebug(
                "unregisterLimitOrderCallback | residual quote reservation {} for order #{}, no active orders in book #{}",
                resAmount, resOrderId, bookIdCanon);
        }
    }
    if (account.activeOrders()[bookId].empty() && balances.base.getReserved() > 0_dec) {
        for (const auto& [resOrderId, resAmount] : balances.base.getReservations()) {
            simulation()->logDebug(
                "unregisterLimitOrderCallback | residual base reservation {} for order #{}, no active orders in book #{}",
                resAmount, resOrderId, bookIdCanon);
        }
    }
}

//-------------------------------------------------------------------------

void MultiBookExchangeAgent::marketOrderProcessedCallback(
    MarketOrder::Ptr marketOrder, OrderContext ctx)
{
    auto& account = accounts()[ctx.agentId];
    account.activeOrders()[ctx.bookId].erase(marketOrder);
    markDirty(account, ctx.bookId);
    taosim::accounting::Balances& balances = account[ctx.bookId];

    if (balances.canFree(marketOrder->id())){
        balances.freeReservation(marketOrder->id(), m_books[ctx.bookId]->bestAsk(),
            m_books[ctx.bookId]->bestBid(), m_books[ctx.bookId]->bestAsk(), marketOrder->direction(), 
            simulation()->bookIdCanon(ctx.bookId));
    }
}

//-------------------------------------------------------------------------
