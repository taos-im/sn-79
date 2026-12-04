/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */

// A stop-loss or take-profit close drains the slot that fired, not the oldest slot of its agent's FIFO.
// With two stops on one position the newer can fire first; its close's fill drained the FIFO oldest
// first, so the older stop lost its triggers and the position it covered was left unprotected while the fired slot,
// with no triggers left, stayed. A slot now records the order that opened it and whether it fired; a close names the
// position order it was spawned for and drains that order's fired slot first. A checkpoint carries both fields.

#include "Order.hpp"
#include <taosim/checkpoint/serialization/matching/SLTPContainer.hpp>
#include <taosim/decimal/decimal.hpp>
#include <taosim/matching/SLTPContainer.hpp>
#include <taosim/serialization/msgpack/common.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <vector>

//-------------------------------------------------------------------------

using namespace taosim;
using namespace taosim::matching;
using namespace taosim::literals;

using namespace testing;

//-------------------------------------------------------------------------

namespace
{

constexpr BookId kBook{};
constexpr AgentId kAgent{3};
constexpr OrderID kOlder{1};
constexpr OrderID kNewer{2};
constexpr OrderID kClose{99};
constexpr auto kSellClosing = static_cast<size_t>(OrderDirection::SELL);

class SLTPCloseDrainsItsFiredSlotTest : public Test
{
protected:
    void SetUp() override
    {
        container.resize(1);
        container.setDispatch([this](const SLTPEntry& entry, decimal_t) { dispatched.push_back(entry); });
        // Two long positions of 5, each with its own stop: the older at 80, the newer at 95.
        open(kOlder, DEC(-0.20));
        open(kNewer, DEC(-0.05));
        container.onPriceUpdate(kBook, 100_dec);
    }

    void open(OrderID orderId, decimal_t stopLoss)
    {
        container.onOrderCreated({
            .orderId = orderId,
            .bookId = kBook,
            .agentId = kAgent,
            .originatingSide = OrderDirection::BUY,
            .volume = 5_dec,
            .leverage = 0_dec,
            .stopLoss = stopLoss
        });
        container.onOrderTrade({
            .bookId = kBook,
            .originatingOrderId = orderId,
            .agentId = kAgent,
            .side = OrderDirection::BUY,
            .fillPrice = 100_dec,
            .filledVolume = 5_dec
        });
    }

    void sell(OrderID orderId, decimal_t volume, std::optional<OrderID> closes = {})
    {
        container.onOrderTrade({
            .bookId = kBook,
            .originatingOrderId = orderId,
            .agentId = kAgent,
            .side = OrderDirection::SELL,
            .fillPrice = 94_dec,
            .filledVolume = volume,
            .closes = closes
        });
    }

    [[nodiscard]] std::list<Slot>& fifo() { return container.books()[kBook].openSlots[kAgent][kSellClosing]; }

    SLTPContainer container;
    std::vector<SLTPEntry> dispatched;
};

}  // namespace

//-------------------------------------------------------------------------

TEST_F(SLTPCloseDrainsItsFiredSlotTest, AFiringMarksItsSlotAndKeepsItsVolume)
{
    container.onPriceUpdate(kBook, 94_dec);

    ASSERT_EQ(dispatched.size(), 1u);
    EXPECT_EQ(dispatched.front().originatingOrderId, kNewer);
    ASSERT_EQ(fifo().size(), 2u);
    EXPECT_EQ(fifo().front().originatingOrderId, kOlder);
    EXPECT_FALSE(fifo().front().fired);
    EXPECT_EQ(fifo().back().originatingOrderId, kNewer);
    EXPECT_TRUE(fifo().back().fired);
    EXPECT_EQ(fifo().back().volume, 5_dec);
}

TEST_F(SLTPCloseDrainsItsFiredSlotTest, TheClosesFillDrainsTheFiredSlotAndTheOlderStopStaysLive)
{
    container.onPriceUpdate(kBook, 94_dec);
    sell(kClose, 5_dec, kNewer);

    ASSERT_EQ(fifo().size(), 1u) << "the close drained more than its fired slot";
    EXPECT_EQ(fifo().front().originatingOrderId, kOlder) << "the close drained the older, live slot";
    EXPECT_FALSE(fifo().front().fired);
    EXPECT_EQ(fifo().front().volume, 5_dec);
    ASSERT_EQ(container.books()[kBook].triggers.size(), 1u) << "the older stop lost its trigger";
    EXPECT_EQ(container.books()[kBook].triggers.begin()->second.originatingOrderId, kOlder);

    dispatched.clear();
    container.onPriceUpdate(kBook, 79_dec);
    ASSERT_EQ(dispatched.size(), 1u) << "the older position is no longer protected";
    EXPECT_EQ(dispatched.front().originatingOrderId, kOlder);
}

TEST_F(SLTPCloseDrainsItsFiredSlotTest, AnOwnersSellStillDrainsTheOldestSlotFirst)
{
    sell(kClose, 5_dec);

    ASSERT_EQ(fifo().size(), 1u);
    EXPECT_EQ(fifo().front().originatingOrderId, kNewer);
}

TEST_F(SLTPCloseDrainsItsFiredSlotTest, ACheckpointCarriesTheOpeningOrderAndTheFiring)
{
    container.onPriceUpdate(kBook, 94_dec);

    taosim::serialization::BinaryStream stream;
    msgpack::packer packer{stream};
    packer.pack(container.books()[kBook]);
    const auto handle = msgpack::unpack(stream.data(), stream.size());
    SLTPPerBook restored;
    handle.get().convert(restored);

    const auto& slots = restored.openSlots[kAgent][kSellClosing];
    ASSERT_EQ(slots.size(), 2u);
    EXPECT_EQ(slots.front().originatingOrderId, kOlder);
    EXPECT_FALSE(slots.front().fired);
    EXPECT_EQ(slots.back().originatingOrderId, kNewer);
    EXPECT_TRUE(slots.back().fired);
}

//-------------------------------------------------------------------------
