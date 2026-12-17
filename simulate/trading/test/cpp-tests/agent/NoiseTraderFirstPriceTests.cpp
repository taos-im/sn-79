// SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
// SPDX-License-Identifier: MIT
//
// A noise trader's first wakeup on a book with no best bid prices from its own last price, which nothing set before
// that wakeup, so the order it placed depended on whatever memory the agent was built in. Configured, its price is the
// market's initial price, as a stylized trader's is.

#include <taosim/agent/NoiseTraderAgent.hpp>

#include "MultiBookExchangeAgent.hpp"
#include "Simulation.hpp"
#include "util.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <memory>

namespace fs = std::filesystem;

namespace
{

const auto kTestDataPath = fs::path{__FILE__}.parent_path().parent_path() / "data";

}  // namespace

TEST(NoiseTraderFirstPrice, AConfiguredNoiseTraderPricesFromTheMarketsInitialPrice)
{
    const auto nodes = taosim::util::parseSimulationFile(kTestDataPath / "HFTRebalance.xml");
    auto simulation = std::make_unique<Simulation>();
    simulation->setDebug(false);
    simulation->configure(nodes.simulation);
    const auto initial = taosim::util::decimal2double(simulation->exchange()->config2().initialPrice);
    ASSERT_GT(initial, 0.0);

    size_t noiseTraders{};
    for (const auto& agent : simulation->agents()) {
        if (const auto* noise = dynamic_cast<const taosim::agent::NoiseTraderAgent*>(agent.get())) {
            EXPECT_DOUBLE_EQ(noise->price(), initial) << agent->name() << " starts from a price nothing set";
            ++noiseTraders;
        }
    }
    EXPECT_GT(noiseTraders, 0u) << "the configuration holds no noise trader";
}
