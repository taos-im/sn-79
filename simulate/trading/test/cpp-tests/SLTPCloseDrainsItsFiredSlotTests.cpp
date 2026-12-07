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

namespace
{

// Re-packs a checkpoint as 0.6.8 wrote it: each slot (a map with slAtEnd) without the orderId and fired keys.
template<typename Stream>
void packLegacy(msgpack::packer<Stream>& p, const msgpack::object& obj)
{
    const auto named = [](const msgpack::object& key, std::string_view name) {
        return key.type == msgpack::type::STR && key.as<std::string_view>() == name;
    };
    if (obj.type == msgpack::type::ARRAY) {
        p.pack_array(obj.via.array.size);
        for (const auto& item : obj.via.array) packLegacy(p, item);
        return;
    }
    if (obj.type != msgpack::type::MAP) {
        p.pack(obj);
        return;
    }
    bool slot = false;
    for (const auto& kv : obj.via.map) slot = slot || named(kv.key, "slAtEnd");
    const auto dropped = [&](const msgpack::object_kv& kv) {
        return slot && (named(kv.key, "orderId") || named(kv.key, "fired"));
    };
    uint32_t kept = 0;
    for (const auto& kv : obj.via.map) kept += dropped(kv) ? 0 : 1;
    p.pack_map(kept);
    for (const auto& kv : obj.via.map) {
        if (dropped(kv)) continue;
        packLegacy(p, kv.key);
        packLegacy(p, kv.val);
    }
}

}  // namespace

// A 0.6.8 CHECKPOINT has no orderId on a slot, and every one restored with order 0, each book's first order: a position
// opened before the upgrade kept the oldest-first drain for its life, and a close for order 0 could drain a legacy slot
// that had fired. A slot with a live trigger takes the order that trigger names; a
// fired slot, whose triggers are gone and were packed as 0, takes no order's id.
TEST_F(SLTPCloseDrainsItsFiredSlotTest, ALegacyCheckpointsSlotsTakeTheirOrderFromTheirTriggersOrNone)
{
    container.onPriceUpdate(kBook, 94_dec);

    taosim::serialization::BinaryStream current;
    msgpack::packer packer{current};
    packer.pack(container.books()[kBook]);
    const auto unpacked = msgpack::unpack(current.data(), current.size());
    taosim::serialization::BinaryStream legacy;
    msgpack::packer legacyPacker{legacy};
    packLegacy(legacyPacker, unpacked.get());
    const auto handle = msgpack::unpack(legacy.data(), legacy.size());
    SLTPPerBook restored;
    handle.get().convert(restored);

    const auto& slots = restored.openSlots[kAgent][kSellClosing];
    ASSERT_EQ(slots.size(), 2u);
    EXPECT_EQ(slots.front().originatingOrderId, kOlder) << "the live slot did not take the order its stop names";
    EXPECT_FALSE(slots.front().fired);
    EXPECT_TRUE(slots.back().fired) << "a slot whose triggers are both gone is the one that fired";
    EXPECT_NE(slots.back().originatingOrderId, OrderID{0}) << "the fired legacy slot took order 0, a real order's id";
}

//-------------------------------------------------------------------------
