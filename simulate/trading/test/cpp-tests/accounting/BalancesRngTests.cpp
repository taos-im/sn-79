// SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
// SPDX-License-Identifier: MIT
//
// Balances::fromXML draws an account's wealth from the stream it is handed. It used to seed a local
// generator from std::random_device on every call before choosing between it and the stream it was
// handed, so a run building hundreds of thousands of accounts read the device that many times for a
// generator it never drew from; reading the device is slow on hosts where it retries a hardware
// instruction, and that read was most of a run's opening. The local generator is now built only on
// the path that has no stream.

#include <taosim/accounting/Balances.hpp>

#include <gtest/gtest.h>
#include <pugixml.hpp>

#include <random>

using namespace taosim;
using namespace taosim::accounting;

namespace
{

constexpr RoundParams kRound{.baseDecimals = 4, .quoteDecimals = 8};

pugi::xml_node paretoNode(pugi::xml_document& doc)
{
    auto node = doc.append_child("Balances");
    node.append_attribute("type") = "pareto";
    node.append_attribute("scale") = 100.0;
    node.append_attribute("shape") = 2.0;
    node.append_attribute("wealth") = 1000.0;
    node.append_attribute("price") = 2.0;
    node.append_attribute("symbol") = "X";
    return node;
}

}  // namespace

//-------------------------------------------------------------------------

TEST(BalancesRng, AHandedStreamBuildsNoLocalGenerator)
{
    pugi::xml_document doc;
    const auto node = paretoNode(doc);
    std::mt19937 rng{7};
    const auto before = Balances::localWealthRngBuilds();
    for (int i = 0; i < 100; ++i) {
        [[maybe_unused]] const auto bals = Balances::fromXML(node, kRound, &rng);
    }
    EXPECT_EQ(Balances::localWealthRngBuilds(), before);
}

TEST(BalancesRng, NoStreamBuildsOneLocalGeneratorPerCall)
{
    pugi::xml_document doc;
    const auto node = paretoNode(doc);
    const auto before = Balances::localWealthRngBuilds();
    for (int i = 0; i < 3; ++i) {
        [[maybe_unused]] const auto bals = Balances::fromXML(node, kRound);
    }
    EXPECT_EQ(Balances::localWealthRngBuilds(), before + 3);
}

TEST(BalancesRng, TheHandedStreamDecidesTheWealth)
{
    pugi::xml_document doc;
    const auto node = paretoNode(doc);
    std::mt19937 a{11}, b{11};
    for (int i = 0; i < 20; ++i) {
        const auto x = Balances::fromXML(node, kRound, &a);
        const auto y = Balances::fromXML(node, kRound, &b);
        EXPECT_EQ(x.quote->getTotal(), y.quote->getTotal());
        EXPECT_EQ(x.base.getTotal(), y.base.getTotal());
    }
}
