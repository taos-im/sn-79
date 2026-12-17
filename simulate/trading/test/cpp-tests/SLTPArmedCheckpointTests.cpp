/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */

// A close a price band cut stays armed, and fires again at the next block while the price stays past its trigger;
// its owner is told once, on the first cut. A checkpoint carries the armed closes, each with the note that its owner
// was told, so a resume neither drops them nor tells the owner again. A checkpoint written without them loads with
// none, as before.

#include <taosim/checkpoint/serialization/matching/SLTPContainer.hpp>
#include <taosim/decimal/decimal.hpp>
#include <taosim/matching/SLTPContainer.hpp>
#include <taosim/serialization/msgpack/common.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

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

[[nodiscard]] SLTPEntry armedClose(OrderID origin, decimal_t volume)
{
    SLTPEntry entry;
    entry.originatingOrderId = origin;
    entry.agentId = kAgent;
    entry.bookId = kBook;
    entry.closingSide = OrderDirection::SELL;
    entry.volume = volume;
    entry.leverage = 0_dec;
    entry.triggerPrice = 90_dec;
    entry.cross = SLTPCross::AT_OR_BELOW;
    entry.fillPrice = 100_dec;
    entry.isSL = true;
    entry.bandTold = true;
    return entry;
}

[[nodiscard]] SLTPPerBook roundTrip(const SLTPPerBook& book)
{
    taosim::serialization::BinaryStream stream;
    msgpack::packer packer{stream};
    packer.pack(book);
    const auto handle = msgpack::unpack(stream.data(), stream.size());
    SLTPPerBook restored;
    handle.get().convert(restored);
    return restored;
}

}  // namespace

//-------------------------------------------------------------------------

TEST(SLTPArmedCheckpoint, ACheckpointCarriesTheArmedClosesAndThatTheirOwnersWereTold)
{
    SLTPPerBook book;
    book.armed.push_back(armedClose(11, 4_dec));
    book.armed.push_back(armedClose(12, 7_dec));

    const auto restored = roundTrip(book);

    ASSERT_EQ(restored.armed.size(), 2u) << "a resume dropped the closes the band held";
    EXPECT_EQ(restored.armed[0].originatingOrderId, 11u);
    EXPECT_EQ(restored.armed[0].volume, 4_dec);
    EXPECT_EQ(restored.armed[0].triggerPrice, 90_dec);
    EXPECT_EQ(restored.armed[0].closingSide, OrderDirection::SELL);
    EXPECT_TRUE(restored.armed[0].isSL);
    EXPECT_EQ(restored.armed[1].originatingOrderId, 12u);
    EXPECT_EQ(restored.armed[1].volume, 7_dec);
    for (const auto& entry : restored.armed) {
        EXPECT_TRUE(entry.bandTold) << "a resume would tell the owner of close " << entry.originatingOrderId << " again";
    }
}

TEST(SLTPArmedCheckpoint, ATriggerNotYetCutStaysUntold)
{
    SLTPPerBook book;
    auto trigger = armedClose(21, 5_dec);
    trigger.bandTold = false;
    book.triggers.emplace(trigger.triggerPrice, trigger);

    const auto restored = roundTrip(book);

    ASSERT_EQ(restored.triggers.size(), 1u);
    EXPECT_FALSE(restored.triggers.begin()->second.bandTold);
    EXPECT_TRUE(restored.armed.empty());
}

TEST(SLTPArmedCheckpoint, ACheckpointWrittenWithoutArmedClosesLoadsWithNone)
{
    taosim::serialization::BinaryStream stream;
    msgpack::packer packer{stream};
    packer.pack_map(5);
    packer.pack("triggers");        packer.pack_array(0);
    packer.pack("orderInfo");       packer.pack_array(0);
    packer.pack("lastPrice");       packer.pack(91_dec);
    packer.pack("activeSlotCount"); packer.pack(size_t{0});
    packer.pack("openSlots");       packer.pack_array(0);
    const auto handle = msgpack::unpack(stream.data(), stream.size());

    SLTPPerBook restored;
    ASSERT_NO_THROW(handle.get().convert(restored));

    EXPECT_TRUE(restored.armed.empty());
    ASSERT_TRUE(restored.lastPrice.has_value());
    EXPECT_EQ(*restored.lastPrice, 91_dec);
}

//-------------------------------------------------------------------------
