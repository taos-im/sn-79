/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */

// A remote id is never handed out twice. The auto-assigner took the counter's id whether or not an account already
// held it, and accounts reach the registry without moving the counter (an explicit id, a lookup that inserts, a
// counter restored from a checkpoint), so it could overwrite an agent's account; and the explicit path's bump wrapped
// to a negative counter at the top of the id range.

#include <taosim/accounting/AccountRegistry.hpp>

#include <gtest/gtest.h>

#include <limits>

using namespace taosim;

TEST(AccountRegistry, TheAutoAssignerSkipsAnIdAnAccountAlreadyHolds)
{
    accounting::AccountRegistry registry;
    ASSERT_TRUE(registry.registerRemote(AgentId{3}, accounting::Account::Holdings{}));
    registry.remoteIdCounter() = 3;  // as a resume can set it, below an id it already holds

    const auto id = registry.registerRemote(accounting::Account{});

    EXPECT_NE(id, AgentId{3}) << "the auto-assigner handed out an id an account already held";
    EXPECT_TRUE(registry.contains(AgentId{3}));
    EXPECT_TRUE(registry.contains(id));
}

TEST(AccountRegistry, AnExplicitIdAtTheTopOfTheRangeDoesNotWrapTheCounter)
{
    accounting::AccountRegistry registry;
    ASSERT_TRUE(
        registry.registerRemote(std::numeric_limits<AgentId>::max(), accounting::Account::Holdings{}));

    EXPECT_GE(registry.remoteIdCounter(), AgentId{0}) << "the counter wrapped past the top of the id range";
}
