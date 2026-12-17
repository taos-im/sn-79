/*
 * SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "Agent.hpp"
#include "IConfigurable.hpp"
#include "IMessageable.hpp"
#include "LocalAgentManager.hpp"
#include <taosim/message/Message.hpp>
#include <taosim/message/MessageQueue.hpp>
#include <taosim/simulation/SharedResources.hpp>
#include <taosim/simulation/SimulationConfig.hpp>
#include <taosim/simulation/SimulationSignals.hpp>
#include <taosim/simulation/SimulationState.hpp>
#include <taosim/simulation/ISimulation.hpp>
#include <taosim/replay/ReplayDesc.hpp>
#include <common.hpp>

#include <fmt/core.h>

#include <barrier>
#include <map>
#include <optional>
#include <tuple>
#include <valarray>

//-------------------------------------------------------------------------

class MultiBookExchangeAgent;

//-------------------------------------------------------------------------

class Simulation
    : public taosim::simulation::ISimulation,
      public IMessageable,
      public IConfigurable
{
public:
    Simulation() noexcept;
    Simulation(
        uint32_t blockIdx,
        uint32_t blockDim,
        const fs::path& logDir,
        const taosim::simulation::SharedResources* sharedResources,
        bool replayMode = false,
        taosim::replay::ReplayDesc = {});

    void dispatchMessage(
        Timestamp occurrence,
        Timestamp delay,
        const std::string& source,
        const std::string& target,
        const std::string& type,
        MessagePayload::Ptr payload = MessagePayload::create<EmptyPayload>()) const;

    template<typename... PrioArgs>
    requires std::constructible_from<taosim::message::PrioritizedMessage, Message::Ptr, PrioArgs...>
    void dispatchMessageWithPriority(
        Timestamp occurrence,
        Timestamp delay,
        const std::string& source,
        const std::string& target,
        const std::string& type,
        MessagePayload::Ptr payload,
        PrioArgs&&... prioArgs) const
    {
        queueMessageWithPriority(
            Message::create(occurrence, occurrence + delay, source, target, type, payload),
            std::forward<PrioArgs>(prioArgs)...);
    }

    void dispatchGenericMessage(
        Timestamp occurrence,
        Timestamp delay,
        const std::string& source,
        const std::string& target,
        const std::string& type,
        std::map<std::string, std::string> payload) const;

    void queueMessage(const Message::Ptr& msg) const;

    template<typename... Args>
    requires std::constructible_from<taosim::message::PrioritizedMessage, Args...>
    void queueMessageWithPriority(Args&&... args) const
    {
        m_messageQueue.push(taosim::message::PrioritizedMessage(std::forward<Args>(args)...));
    }

    // `leaving` is the manager's barrier-aligned stop latch; see SimulationManager::requestStop.
    template<typename Fn>
    void simulate(std::barrier<Fn>& barrier, const bool& leaving)
    {
        if (m_state == taosim::simulation::SimulationState::STOPPED) return;
        else if (m_state == taosim::simulation::SimulationState::INACTIVE) start();

        while (m_time.current < m_time.start + m_time.duration) {
            step();
            clearFilledOrders();  // before the barrier, so before the completion publishes
            barrier.arrive_and_wait();
            // AFTER THE BARRIER, NEVER BEFORE. Every block reads the value the completion function
            // just wrote, so they all leave on the same iteration. A block that broke out early
            // would strand its siblings in arrive_and_wait for ever: the barrier expects a fixed
            // number of arrivals and this loop never calls arrive_and_drop.
            if (leaving) break;
        }

        stop();
        fmt::println("end");
    }

    void simulate();

    [[nodiscard]] taosim::accounting::Account& account(const LocalAgentId& id) const noexcept;
    [[nodiscard]] auto&& agents(this auto&& self) noexcept { return self.m_localAgentManager->agents(); }
    [[nodiscard]] Timestamp currentTimestamp() const noexcept;
    [[nodiscard]] Timestamp duration() const noexcept;
    // Identity of the instruction currently being dispatched, empty outside dispatch. See
    // OrderClientContext::instrSeq for why this is optional rather than a counter starting at 0.
    [[nodiscard]] std::optional<uint64_t> currentInstructionSeq() const noexcept
    {
        return m_instructionSeq;
    }
    void beginInstruction() noexcept { m_instructionSeq = ++m_instructionCounter; }

    // How many times the engine has started from a save. Set once the exchange's checkpoint is loaded; every order
    // placed records it in its client context.
    [[nodiscard]] uint64_t resumeCount() const noexcept { return m_resumeCount; }
    void setResumeCount(uint64_t count) noexcept { m_resumeCount = count; }
    void endInstruction() noexcept { m_instructionSeq.reset(); }
    [[nodiscard]] MultiBookExchangeAgent* exchange() const noexcept { return m_exchange; }
    [[nodiscard]] taosim::agent::DistributedProxyAgent* proxy() const noexcept { return m_proxy; }
    [[nodiscard]] taosim::simulation::SimulationSignals& signals() const noexcept;
    [[nodiscard]] std::mt19937& rng() const noexcept;
    [[nodiscard]] const taosim::simulation::SimulationConfig& config() const noexcept { return m_config2; }
    [[nodiscard]] const std::unique_ptr<LocalAgentManager>& localAgentManager() const noexcept { return m_localAgentManager; }
    [[nodiscard]] auto&& time(this auto&& self) noexcept { return self.m_time; }
    [[nodiscard]] uint32_t blockIdx() const noexcept { return m_blockIdx; }
    // The canonical id of this Simulation's local book 0. Uniform blocks number from
    // blockIdx * blockDim; a multi-asset realization is numbered from the sum of the book
    // counts before it, which the orchestrator sets before configure().
    [[nodiscard]] BookId bookIdBase() const noexcept { return m_bookIdBase; }
    void setBookIdBase(BookId base) noexcept { m_bookIdBase = base; }
    [[nodiscard]] auto&& logWindow(this auto&& self) noexcept { return self.m_logWindow; }

    // Wall-clock nanoseconds of the chain block being processed, or 0 when there is no chain.
    //
    // Set once per batch in exchange mode from the chain's block timestamp, which is the same value the
    // validator puts on its ingest payload and therefore the clock the trades tape, agent_fills and
    // the events stream all report against. Log records stamped from it agree with those surfaces
    // instead of carrying a third clock.
    //
    // ZERO IS THE SIMULATION CASE and every consumer must fall back to its existing behaviour on
    // zero: simulation has no blocks, its timestamps are sim-relative and its logs are correct as
    // they are. Nothing about sim logging changes.
    [[nodiscard]] Timestamp blockTimestamp() const noexcept { return m_blockTimestamp; }
    void setBlockTimestamp(Timestamp ns) noexcept { m_blockTimestamp = ns; }
    [[nodiscard]] auto&& messageQueue(this auto&& self) noexcept { return self.m_messageQueue; }
    [[nodiscard]] bool replayMode() const noexcept { return m_replayMode; }
    [[nodiscard]] const auto& replayDesc() const noexcept { return m_replayDesc; }
    [[nodiscard]] auto&& timestampToMidPrice(this auto&& self) noexcept { return self.m_timestampToMidPrice; }
    [[nodiscard]] std::string_view id() const noexcept { return m_id; }
    [[nodiscard]] std::string_view configSv() const noexcept { return m_config; }
    [[nodiscard]] auto&& state(this auto&& self) noexcept { return self.m_state; }
    [[nodiscard]] const taosim::simulation::SharedResources* sharedResources() const noexcept { return m_sharedResources; }

    [[nodiscard]] bool shouldAdjustLimitPrice(Message::Ptr msg) const noexcept
    {
        return m_replayMode
            && m_replayDesc.adjustLimitPrices
            && !isReplacedAgent(msg->source)
            && !isInitAgent(msg->source);
    }

    [[nodiscard]] bool isReplacedAgent(const std::string& name) const noexcept;
    [[nodiscard]] bool isInitAgent(const std::string& name) const noexcept;

    [[nodiscard]] BookId bookIdCanon(BookId bookId) const noexcept
    {
        return m_bookIdBase + bookId;
    }
    
    virtual const fs::path& logDir() const noexcept override { return m_logDir; }
    // The run's root, where the validator writes the seed files: a multi-asset realization logs into its
    // own directory below it. A single-config run's root is its log directory.
    [[nodiscard]] const fs::path& runDir() const noexcept { return m_runDir.empty() ? m_logDir : m_runDir; }
    void setRunDir(fs::path dir) { m_runDir = std::move(dir); }
    // The fundamental's step seed as the validator last delivered it with a batch: the public randomness round and
    // the first 8 bytes of its randomness. Each delivery bears a new generation, so each book takes it once.
    struct StepSeed { uint64_t round{}; uint64_t word{}; uint64_t generation{}; };
    void setStepSeed(uint64_t round, uint64_t word) noexcept { m_stepSeed = {round, word, ++m_stepSeedGeneration}; }
    [[nodiscard]] const std::optional<StepSeed>& stepSeed() const noexcept { return m_stepSeed; }
    virtual void receiveMessage(Message::Ptr msg) override;
    virtual void configure(const pugi::xml_node& node) override;

    template<typename... Args>
    void logDebug(fmt::format_string<Args...> fmt, Args&&... args) const noexcept
    {
        if (m_debug) {
            fmt::println(fmt, std::forward<Args>(args)...);
        }
    }
    
    void logDebug(std::string_view sv) const noexcept
    {
        if (m_debug) {
            fmt::println("[DEBUG] {}", sv);
        }
    }

    void setDebug(bool flag) noexcept { m_debug = flag; }
    [[nodiscard]] bool debug() const noexcept { return m_debug; }

    template<typename... Args>
    void logError(fmt::format_string<Args...> fmt, Args&&... args) const noexcept
    {
        if (m_error) {
            fmt::println(fmt, std::forward<Args>(args)...);
        }
    }

    void setError(bool flag) noexcept { m_error = flag; }
    [[nodiscard]] bool error() const noexcept { return m_error; }

    // GBM trajectory cache shared across agents that sample the same path at
    // configure-time (e.g. all StylizedTraderAgent instances within a block use
    // identical S0/mu/sigma/N and a seed derived only from bookId).  Single
    // threaded by design — configure() runs serially per block.
    const std::valarray<double>& getOrComputeGbmPath(
        uint64_t seed, double S0, double mu, double sigma, uint32_t N);

    // Lifecycle, driven by the owning runner (a SimulationManager block task or a
    // multi-asset worker cohort): start() (idempotent via state) -> step()* -> stop().
    void start();
    void stop();
    void step();
    void clearFilledOrders() noexcept;
    void deliverMessage(const Message::Ptr& msg);

    [[nodiscard]] static std::unique_ptr<Simulation> fromXML(pugi::xml_node node);

private:
    std::optional<uint64_t> m_instructionSeq;
    uint64_t m_instructionCounter{};
    uint64_t m_resumeCount{};

    void configureAgents(pugi::xml_node node);
    void configureLogging(pugi::xml_node node);

    void updateTime(Timestamp newTime)
    {
        if (newTime == m_time.current) [[unlikely]] return;
        Timestamp oldTime = std::exchange(m_time.current, newTime);
        m_signals.time({.begin = oldTime + 1, .end = newTime});
    }

    mutable taosim::message::MessageQueue m_messageQueue;
    taosim::simulation::SimulationState m_state{taosim::simulation::SimulationState::INACTIVE};
    struct { Timestamp start, duration, step, current; } m_time;
    mutable taosim::simulation::SimulationSignals m_signals;
    std::unique_ptr<LocalAgentManager> m_localAgentManager;
    MultiBookExchangeAgent* m_exchange{};
    taosim::agent::DistributedProxyAgent* m_proxy{};
    mutable std::mt19937 m_rng;
    std::string m_id;
    std::string m_config;
    bool m_debug = false;
    bool m_error = false;
    fs::path m_logDir;
    fs::path m_runDir;
    std::optional<StepSeed> m_stepSeed;
    uint64_t m_stepSeedGeneration{};
    taosim::simulation::SimulationConfig m_config2;
    uint32_t m_blockIdx{};
    uint32_t m_blockDim{};
    BookId m_bookIdBase{};
    fs::path m_baseLogDir;
    Timestamp m_logWindow{};
    Timestamp m_blockTimestamp{};
    bool m_replayMode{};
    taosim::replay::ReplayDesc m_replayDesc;
    const taosim::simulation::SharedResources* m_sharedResources{};
    std::unordered_map<Timestamp, taosim::decimal_t> m_timestampToMidPrice;
    // (seed, S0, mu, sigma, N) -> generated GBM trajectory.  std::map so
    // references into stored valarrays remain valid as entries are inserted.
    std::map<std::tuple<uint64_t, double, double, double, uint32_t>,
             std::valarray<double>> m_gbmPathCache;

    friend class LocalAgentManager;
    friend class MultiBookExchangeAgent;
};

//-------------------------------------------------------------------------
