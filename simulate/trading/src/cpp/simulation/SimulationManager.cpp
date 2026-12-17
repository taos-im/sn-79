/*
 * SPDX-FileCopyrightText: 2025 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#include <taosim/checkpoint/CheckpointError.hpp>
#include <taosim/message/ExchangeOriginated.hpp>
#include <taosim/simulation/JsonResponses.hpp>
#include <taosim/checkpoint/CheckpointFormat.hpp>
#include <taosim/checkpoint/helpers.hpp>
#include <taosim/checkpoint/serialization/helpers.hpp>
#include <taosim/filesystem/TempPath.hpp>
#include <taosim/filesystem/utils.hpp>
#include <taosim/message/MultiBookMessagePayloads.hpp>
#include <taosim/message/PayloadFactory.hpp>
#include <taosim/process/helpers.hpp>
#include <taosim/replay/helpers.hpp>
#include <taosim/serialization/msgpack/common.hpp>
#include <taosim/serialization/msgpack/utils.hpp>
#include <taosim/simulation/SimulationError.hpp>
#include <taosim/simulation/SimulationManager.hpp>
#include <taosim/simulation/helpers.hpp>
#include <taosim/simulation/serialization/ValidatorRequest.hpp>
#include <taosim/simulation/util.hpp>
#include <taosim/simulation/ValidatorAnswer.hpp>
#include <taosim/util/SLTPDebug.hpp>
#include <taosim/xml/helpers.hpp>


#include <boost/algorithm/string.hpp>
#include <boost/uuid/random_generator.hpp>
#include <boost/uuid/uuid.hpp>
#include <boost/uuid/uuid_io.hpp>
#include <date/date.h>
#include <date/tz.h>
#include <fmt/chrono.h>
#include <fmt/format.h>
#include <msgpack.hpp>

#include <barrier>
#include <latch>
#include <csignal>
#include <ranges>
#include <source_location>
#include <thread>

//-------------------------------------------------------------------------

namespace taosim::simulation
{

//-------------------------------------------------------------------------

namespace
{

// ASYNC-SIGNAL-SAFE BY CONSTRUCTION. A handler may call almost nothing, but a lock-free atomic
// store is explicitly permitted, and std::atomic_bool is lock-free everywhere this builds. The
// handler does nothing else -- no allocation, no I/O, no locks -- because everything that matters
// happens later, at the barrier, where the state is consistent.
std::atomic_bool g_stopRequested{false};

extern "C" void onStopSignal(int) noexcept
{
    g_stopRequested.store(true, std::memory_order_release);
}

}  // namespace

void requestStop() noexcept
{
    g_stopRequested.store(true, std::memory_order_release);
}

bool stopRequested() noexcept
{
    return g_stopRequested.load(std::memory_order_acquire);
}

//-------------------------------------------------------------------------


//-------------------------------------------------------------------------
// Single entry point of the SimulationOrchestrator interface; dispatches to the
// concrete run based on how this manager was built.

void SimulationManager::run()
{
    if (m_replayMode) {
        if (m_replayManager->desc().bookId) {
            runReplay();
        } else {
            runReplayAdvanced();
        }
    } else {
        runSimulations();
    }
}

//-------------------------------------------------------------------------

void SimulationManager::runSimulations()
{
    std::barrier barrier{
        m_blockInfo.count,
        [&] {
            // Each block cleared its filled orders before arriving (Simulation::simulate), in parallel.
            publishState();
            m_stepSignal();
            // THE ONE POINT WHERE A CHECKPOINT IS CONSISTENT. Every block has arrived, none has
            // resumed, and the periodic checkpoint rides this same signal. Deciding here -- rather
            // than in each block after the barrier -- makes "write the checkpoint" and "leave" a
            // single observation of the request.
            m_leaving = stopRequested();
            if (m_leaving && m_checkpointManager != nullptr) {
                m_checkpointManager->saveCheckpointOnShutdown();
            }
        }};
    std::latch latch{m_blockInfo.count};

    publishStartInfo();

    for (auto& simulation : m_simulations) {
        boost::asio::post(
            *m_threadPool,
            [&] {
                simulation->simulate(barrier, m_leaving);
                latch.count_down();
            });
    }
    latch.wait();

    // The validator takes the end notice as the end of the run and opens the next one. A stopped run
    // resumes from its shutdown checkpoint, so it sends none.
    if (m_leaving) {
        fmt::println("Stopped on request; no end notice published");
        return;
    }
    publishEndInfo();
}

//-------------------------------------------------------------------------

void SimulationManager::runReplay()
{
    const auto& replayDesc = m_replayManager->desc();

    const auto& simulation = m_simulations.at(*replayDesc.bookId / m_blockInfo.dimension);

    for (const auto& [simulation, path] : views::zip(m_simulations, m_replayManager->initialBalancesPaths())) {
        rapidjson::Document balancesJson = json::loadJson(path);
        for (const auto& member : balancesJson.GetObject()) {
            const auto name = member.name.GetString();
            const AgentId agentId = std::stoi(name);
            BookId bookId{};
            for (const auto& balsJson : balancesJson[name].GetArray()) {
                auto& bals = simulation->exchange()->accounts().at(agentId).at(bookId);
                bals.base = taosim::accounting::Balance(
                    taosim::json::getDecimal(balsJson["base"]),
                    "",
                    bals.m_roundParams.baseDecimals);
                bals.quote = std::make_shared<taosim::accounting::Balance>(
                    taosim::json::getDecimal(balsJson["quote"]),
                    "",
                    bals.m_roundParams.quoteDecimals);
                ++bookId;
            }
        }
    }

    for (auto&& pathGroup : m_replayManager->runtimePathGroups()[*replayDesc.bookId]) {
        auto&& [replayLogFile, L2LogFile] = pathGroup;
        std::ifstream ifs{replayLogFile, std::ios::in};
        std::vector<std::string> lines;
        std::string buf;
        std::getline(ifs, buf);
        size_t lineCounter{1};
        simulation->timestampToMidPrice() =
            replay::helpers::makeTimestampToMidPriceMapping(L2LogFile);
        while (true) {
            lines.clear();
            while (std::getline(ifs, buf)) {
                lines.push_back(buf);
                ++lineCounter;
            }
            if (lines.empty()) break;
            for (const auto& line : lines) {
                Message::Ptr msg = replay::helpers::createMessageFromLogFileEntry(line, lineCounter);
                if (simulation->isReplacedAgent(msg->source)) continue;
                simulation->queueMessage(msg);
                simulation->time().duration = msg->arrival;
            }
        }
    }

    simulation->simulate();
}

//-------------------------------------------------------------------------

void SimulationManager::runReplayAdvanced()
{
    for (const auto& [simulation, path] : views::zip(m_simulations, m_replayManager->initialBalancesPaths())) {
        rapidjson::Document balancesJson = json::loadJson(path);
        for (const auto& member : balancesJson.GetObject()) {
            const auto name = member.name.GetString();
            const AgentId agentId = std::stoi(name);
            BookId bookId{};
            for (const auto& balsJson : balancesJson[name].GetArray()) {
                auto& bals = simulation->exchange()->accounts().at(agentId).at(bookId);
                bals.base = taosim::accounting::Balance(
                    taosim::json::getDecimal(balsJson["base"]),
                    "",
                    bals.m_roundParams.baseDecimals);
                bals.quote = std::make_shared<taosim::accounting::Balance>(
                    taosim::json::getDecimal(balsJson["quote"]),
                    "",
                    bals.m_roundParams.quoteDecimals);
                ++bookId;
            }
        }
    }

    struct BookReplayFilesState
    {
        std::vector<std::ifstream> fileStreams;
        std::vector<size_t> lineCounters;
        size_t currentFileIdx{};

        [[nodiscard]] auto& currentFile()
        {
            return fileStreams.at(std::min(currentFileIdx, fileStreams.size() - 1));
        }
    
        [[nodiscard]] size_t currentLineCounter() const noexcept
        {
            return lineCounters.at(std::min(currentFileIdx, lineCounters.size() - 1));
        }
    
        [[nodiscard]] bool done() const noexcept { return currentFileIdx >= fileStreams.size(); }
    
        bool getLine(std::string& buf)
        {
            if (done()) return false;
            if (!std::getline(currentFile(), buf)) {
                ++currentFileIdx;
                if (done()) return false;
                std::getline(currentFile(), buf);
            }
            ++lineCounters.at(currentFileIdx);
            return true;
        }
    };

    /*auto bookIdToReplayFilesState = bookIdToReplayLogPaths
        | views::transform([](auto&& replayLogPaths) {
            return BookReplayFilesState{
                .fileStreams = replayLogPaths
                    | views::transform([](auto&& path) {
                        std::ifstream ifs{path, std::ios::in};
                        std::string sink;
                        std::getline(ifs, sink);  // Discard header.
                        return ifs;
                    })
                    | ranges::to<std::vector>,
                .lineCounters = std::vector<size_t>(replayLogPaths.size(), 1)
            };
        })
        | ranges::to<std::vector>;

    m_stepSignal.connect([&] {
        const auto& reprSimu = m_simulations.front();
        const auto& time = reprSimu->time();
        const auto cutoff = time.current + time.step;
        for (BookId bookId{}; bookId < bookIdToReplayFilesState.size(); ++bookId) {
            const auto& simulation = m_simulations.at(bookId / m_blockInfo.dimension);
            auto& state = bookIdToReplayFilesState.at(bookId);
            if (state.done()) continue;
            std::string lineBuf;
            while (true) {
                if (!state.getLine(lineBuf)) break;
                const auto msg = replay::helpers::createMessageFromLogFileEntry(
                    lineBuf, state.currentLineCounter() - 1);
                if (simulation->isReplacedAgent(msg->source)) continue;
                simulation->queueMessage(msg);
                simulation->time().duration = msg->arrival;
                if (msg->arrival >= cutoff) break;
            }
        }
    });*/

    runSimulations();
}

//-------------------------------------------------------------------------

void SimulationManager::publishStartInfo()
{
    if (!online() || m_simulations.front()->state() != SimulationState::INACTIVE) return;

    rapidjson::Document json = [this] {
        const auto& reprSimu = m_simulations.front();
        const auto msg = Message::create(
            reprSimu->time().start,
            0,
            "SIMULATION",
            "*",
            "EVENT_SIMULATION_START",
            MessagePayload::create<StartSimulationPayload>(m_logDir.generic_string()));
        rapidjson::Document json{rapidjson::kObjectType};
        auto& allocator = json.GetAllocator();
        json.AddMember(
            "messages",
            [&] {
                rapidjson::Document messagesJson{rapidjson::kArrayType, &allocator};
                rapidjson::Document msgJson{&allocator};
                msg->jsonSerialize(msgJson);
                messagesJson.PushBack(msgJson, allocator);
                return messagesJson;
            }().Move(),
            allocator);
        return json;
    }();
    rapidjson::Document res;

    net::asio::io_context ctx;
    net::asio::co_spawn(
        ctx,
        net::asyncSendOverNetwork(net::AsyncSendContext{
            .logger = *m_simulations.front(),
            .netInfo = m_netInfo,
            .reqBody = json,
            .endpoint = m_generalMsgEndpoint,
            .resJson = res
        }),
        net::asio::detached);
    ctx.run();
}

//-------------------------------------------------------------------------

void SimulationManager::publishEndInfo()
{
    if (!online()) return;

    rapidjson::Document json = [this] {
        const auto& reprSimu = m_simulations.front();
        const auto msg = Message::create(
            reprSimu->time().start,
            0,
            "SIMULATION",
            "*",
            "EVENT_SIMULATION_END",
            MessagePayload::create<EmptyPayload>());
        rapidjson::Document json{rapidjson::kObjectType};
        auto& allocator = json.GetAllocator();
        json.AddMember(
            "messages",
            [&] {
                rapidjson::Document messagesJson{rapidjson::kArrayType, &allocator};
                rapidjson::Document msgJson{&allocator};
                msg->jsonSerialize(msgJson);
                messagesJson.PushBack(msgJson, allocator);
                return messagesJson;
            }().Move(),
            allocator);
        return json;
    }();
    rapidjson::Document res;

    net::asio::io_context ctx;
    net::asio::co_spawn(
        ctx,
        net::asyncSendOverNetwork(net::AsyncSendContext{
            .logger = *m_simulations.front(),
            .netInfo = m_netInfo,
            .reqBody = json,
            .endpoint = m_generalMsgEndpoint,
            .resJson = res
        }),
        net::asio::detached);
    ctx.run();
}

//-------------------------------------------------------------------------

void SimulationManager::publishState()
{
    if (warmingUp() || !online()) return;

    if (m_useMessagePack) {
        publishStateMessagePack();
    } else {
        publishStateJson();
    }
}

//-------------------------------------------------------------------------

void SimulationManager::publishStateJson()
{
    rapidjson::Document stateJson = makeStateJson();
    rapidjson::Document resJson;

    net::asio::io_context ctx;
    net::asio::co_spawn(
        ctx,
        net::asyncSendOverNetwork(net::AsyncSendContext{
            .logger = *m_simulations.front(),
            .netInfo = m_netInfo,
            .reqBody = stateJson,
            .endpoint = m_bookStateEndpoint,
            .resJson = resJson
        }),
        net::asio::detached);
    ctx.run();

    const auto& reprSimu = m_simulations.front();
    const Timestamp now = reprSimu->currentTimestamp();

    for (auto& message : taosim::simulation::messagesFromJsonResponses(
             resJson["responses"], now, reprSimu->proxy()->name())) {
        queueValidatorResponse(std::move(message), m_simulations, m_blockInfo.dimension);
    }
}

//-------------------------------------------------------------------------

void SimulationManager::publishStateMessagePack()
{
    static constexpr auto ctx = std::source_location::current().function_name();

    const auto& reprSimu = m_simulations.front();
    const auto now = reprSimu->currentTimestamp();

    auto getTime = [] {
        return std::make_optional(std::chrono::high_resolution_clock::now());
    };

    if (m_measureStepWallClockTime && m_measurements.t0parse) {
        const auto t = getTime();
        m_measurements.t1proc = t;
        m_measurements.t0state = t;
    }

    taosim::serialization::HumanReadableStream stream{1uz << 27};
    const serialization::ValidatorRequest req{
        .simulations = m_simulations,
        .logDir = m_logDir,
        .fullDepth = m_fullDepthPending,
        .fullDepthBooks = m_fullDepthBooks,
        .publishIndex = m_publishCount++,
        .checksumEvery = m_bookChecksumEvery,
        .checksumDepth = m_bookChecksumDepth
    };
    msgpack::pack(stream, req);

    bipc::shared_memory_object shmReq{
        bipc::open_or_create,
        s_statePublishShmName.data(),
        bipc::read_write
    };
    // Behind the handshake header once the validator answers with it.
    const auto nonce = m_handshake.next();
    const bool headed = m_handshake.headers();
    const size_t headerSize = headed ? taosim::simulation::kHandshakeHeaderSize : 0;
    const size_t requestSize = headerSize + stream.size();
    shmReq.truncate(requestSize);
    bipc::mapped_region reqRegion{shmReq, bipc::read_write};
    auto* reqBytes = static_cast<char*>(reqRegion.get_address());
    if (headed) taosim::simulation::writeHandshakeHeader(reqBytes, nonce);
    std::memcpy(reqBytes + headerSize, stream.data(), stream.size());

    if (m_measureStepWallClockTime && m_measurements.t0parse) {
        const auto simuTimeDetails = reprSimu->time();
        using namespace std::chrono;
        const std::pair stepTimeSpan{
            duration<Timestamp, std::nano>{simuTimeDetails.current - simuTimeDetails.step},
            duration<Timestamp, std::nano>{simuTimeDetails.current}
        };
        const auto t = getTime();
        m_measurements.t1state = t;
        const auto total = duration<double>(
            *m_measurements.t1state - *m_measurements.t0parse);
        const auto parse = duration<double>(
            *m_measurements.t1parse - *m_measurements.t0parse);
        const auto proc = duration<double>(
            *m_measurements.t1proc - *m_measurements.t0proc);
        const auto state = duration<double>(
            *m_measurements.t1state - *m_measurements.t0state);
        fmt::println(
            "PROCESSED {:%T} - {:%T} ({:.4f}s | PARSE {:.4f}s | PROC {:.4f}s | STATE {:.4f}s)",
            duration_cast<seconds>(stepTimeSpan.first),
            duration_cast<seconds>(stepTimeSpan.second),
            total.count(), parse.count(), proc.count(), state.count());
    }

    // Both queues are drained before each send: a reply left in the response queue (by a validator
    // that answered a previous engine, or a late answer to a resent state) would otherwise be read
    // as the answer to this state, and every later reply would pair one state late.
    //
    // A STOP IS HONOURED WHILE NO VALIDATOR ANSWERS. A stop is acted on once the step completes,
    // after this wait, and a validator that has stopped never answers, so without this the engine
    // waits here until it is killed and writes no shutdown checkpoint. The step then goes unanswered.
    //
    // AN ANSWER NAMING ANOTHER STATE IS DROPPED: a late answer to a state sent again after a reply timeout, which taken
    // as this state's answer put the validator one state behind for good (MultiAssetSimulationOrchestrator.cpp).
    //
    // AND AN ANSWER NAMING ANOTHER NONCE: once states carry the handshake header only the answer to
    // this state's nonce is its answer, and an unanswered state goes out again after 15 s rather than the queue's full
    // timeout, the validator answering a state it already answered from the answer it wrote.
    //
    // A STATE WITH THE HEADER ANSWERED WITHOUT IT GOES OUT AGAIN WITHOUT IT (AnswerWait), as do the states after
    // it: only a validator rolled back to a release that cannot read the header answers so.
    taosim::simulation::AnswerWait answerWait{s_remoteResponsesShmName, m_handshake, now, nonce};
    const auto resByteSize = answerWait.await(
        *m_validatorReqMessageQueue, *m_validatorResMessageQueue, requestSize,
        [] { return stopRequested(); },
        [](std::string_view what) {
            if (what == "stale") return;
            fmt::println("{} /{} timed out, flushing and retrying...",
                what == "send" ? "Sending to" : "Receive from",
                what == "send" ? s_validatorReqMessageQueueName : s_validatorResMessageQueueName);
        },
        [&] { return taosim::simulation::writeWithoutHeader(shmReq, reqBytes, {stream.data(), stream.size()}); });
    const auto& answer = answerWait.answer();
    if (!resByteSize) {
        fmt::println("Stop requested while waiting for the validator; this step goes unanswered");
        if (m_measureStepWallClockTime) {
            const auto t = getTime();
            m_measurements.t1parse = t;
            m_measurements.t0proc = t;
        }
        return;
    }
    // Answered, so the state arrived: what it listed in full need not be listed again (dirtyAccountsOnly).
    for (const auto& simulation : m_simulations) {
        simulation->exchange()->accountsDelivered();
    }
    m_fullDepthPending = false;
    m_fullDepthBooks.clear();
    // An answer dropped in the wait may have carried the validator's one ask for every account in full.
    if (answerWait.droppedAskedFullAccounts()) {
        for (const auto& simulation : m_simulations) simulation->exchange()->requestFullAccounts();
    }

    if (m_measureStepWallClockTime) {
        const auto t = getTime();
        m_measurements.t0parse = t;
    }

    if (!answer) {
        if (m_measureStepWallClockTime) {
            const auto t = getTime();
            m_measurements.t1parse = t;
            m_measurements.t0proc = t;
        }
        return;
    }
    msgpack::object obj = answer->oh.get();

    const Timestamp maxInstructionDelay = reprSimu->config().maxInstructionDelay();
    auto unpackResponse = [&](const msgpack::object& o) {
        if (o.type != msgpack::type::MAP) {
            throw taosim::serialization::MsgPackError{};
        }
        struct Response
        {
            std::optional<AgentId> agentId{};
            std::optional<Timestamp> delay{};
            std::string type{};
            MessagePayload::Ptr payload{};
        };
        Response res;
        for (const auto& [k, val] : o.via.map) {
            auto key = k.as<std::string_view>();
            if (key == "agentId") {
                res.agentId = std::make_optional(val.as<AgentId>());
            }
            else if (key == "delay") {
                res.delay = std::make_optional(val.as<Timestamp>());
            }
            else if (key == "type") {
                res.type = val.as<std::string>();
            }
        }
        if (!res.agentId) {
            throw taosim::serialization::MsgPackError{};
        }
        if (!res.delay) {
            throw taosim::serialization::MsgPackError{};
        }
        if (res.type.empty()) {
            throw taosim::serialization::MsgPackError{};
        }
        taosim::simulation::checkInstructionDelay(*res.delay, maxInstructionDelay);
        taosim::message::refuseExchangeOriginated(res.type);
        for (const auto& [k, val] : o.via.map) {
            auto key = k.as<std::string_view>();
            if (key == "payload") {
                res.payload = PayloadFactory::createFromMessagePack(val, res.type);
                break;
            }
        }
        if (res.payload == nullptr) {
            throw taosim::serialization::MsgPackError{};
        }
        auto msg = std::make_shared<Message>();
        msg->occurrence = now;
        msg->arrival = now + *res.delay;
        msg->source = reprSimu->proxy()->name();
        msg->targets = {reprSimu->exchange()->name()};
        msg->type = fmt::format("{}_{}", "DISTRIBUTED", res.type);
        msg->payload =
            MessagePayload::create<DistributedAgentResponsePayload>(*res.agentId, res.payload);
        return msg;
    };

    if (m_measureStepWallClockTime) {
        const auto t = getTime();
        m_measurements.t1parse = t;
        m_measurements.t0proc = t;
    }
    if (obj.type != msgpack::type::MAP) {
        fmt::println("MAP type check failed for responses");
        return;
    }
    // Before the responses, so a round with none still updates the set.
    if (const auto capped = taosim::simulation::readCappedPairs(obj)) {
        const auto split = taosim::simulation::splitCappedPairs(
            *capped, m_blockInfo.dimension, static_cast<uint32_t>(m_simulations.size()));
        for (const auto& [blockIdx, simulation] : views::enumerate(m_simulations)) {
            simulation->exchange()->setCappedPairs(split[blockIdx]);
        }
    }
    // The fundamental's next step seed, for every block: each book mixes in its own id.
    if (const auto seed = taosim::simulation::readStepSeed(obj)) {
        for (const auto& simulation : m_simulations) {
            simulation->setStepSeed(seed->round, seed->word);
        }
    }
    // Looked up by key rather than by position, and without a size check: the batch carries
    // members beside the responses (the capped pairs and the step seed above), and a member
    // this does not read must not cost the tick its order flow. A batch of one member is the
    // responses, whatever its key.
    const msgpack::object* responsesVal{};
    for (const auto& [k, v] : obj.via.map) {
        const auto key = k.as<std::string_view>();
        if (key == "fullAccounts") {
            // Every account in full in the next publish (dirtyAccountsOnly), asked by a validator that lacks them.
            if (v.type == msgpack::type::BOOLEAN && v.as<bool>()) {
                for (const auto& simulation : m_simulations) simulation->exchange()->requestFullAccounts();
            }
            continue;
        }
        if (key == "fullDepthBooks") {
            // Listed whole in the next publish, asked by a validator whose kept copy differs.
            serialization::readFullDepthBooks(v, m_fullDepthBooks);
            continue;
        }
        if (key != "responses" && obj.via.map.size > 1) continue;
        responsesVal = &v;
    }
    if (responsesVal == nullptr) {
        return;
    }
    const auto& val = *responsesVal;
    if (val.type != msgpack::type::ARRAY) {
        fmt::println("ARRAY type check failed for responses");
        return;
    }
    if (val.via.array.size == 0) {
        return;
    }
    const auto late = taosim::simulation::readLateStates(obj);
    std::vector<Message::Ptr> unpackedResponses;
    size_t responseIdx{};
    std::map<size_t, std::string> responseIdxToError;
    for (const auto& response : val.via.array) {
        try {
            auto msg = unpackResponse(response);
            // A late answer's instructions name the state it was computed on, for the records they write.
            taosim::simulation::tagLateAnswer(response, msg, late);
            unpackedResponses.push_back(std::move(msg));
        } catch (const std::exception& e) {
            responseIdxToError[responseIdx] = e.what();
        }
        ++responseIdx;
    }
    if (responseIdxToError.size() > 0) {
        rapidjson::Document json{rapidjson::kObjectType};
        auto& allocator = json.GetAllocator();
        const auto errorRatio =
            static_cast<float>(responseIdxToError.size()) / val.via.array.size;
        json.AddMember(
            "messages",
            [&] {
                rapidjson::Value messagesJson{rapidjson::kArrayType};
                rapidjson::Value messageJson{rapidjson::kObjectType};
                messageJson.AddMember(
                    "type", rapidjson::Value{"RESPONSES_ERROR_REPORT", allocator}, allocator);
                messageJson.AddMember("timestamp", rapidjson::Value{now}, allocator);
                messageJson.AddMember("errorRatio", rapidjson::Value{errorRatio}, allocator);
                for (const auto& [key, val] : responseIdxToError) {
                    messageJson.AddMember(
                        rapidjson::Value{std::to_string(key).c_str(), allocator},
                        rapidjson::Value{val.c_str(), allocator},
                        allocator);
                }
                messagesJson.PushBack(messageJson, allocator);
                return messagesJson;
            }().Move(),
            allocator);
        rapidjson::Document res;
        net::asio::io_context io;
        net::asio::co_spawn(
            io,
            net::asyncSendOverNetwork(net::AsyncSendContext{
                .logger = *m_simulations.front(),
                .netInfo = m_netInfo,
                .reqBody = json,
                .endpoint = m_generalMsgEndpoint,
                .resJson = res
            }),
            net::asio::detached);
        io.run();
        if (res.HasMember("continue") && res["continue"].GetBool() == false) {
            throw std::runtime_error{fmt::format(
                "{}: Teardown requested by validator; latest error rate: {}; details: {{{}}}",
                ctx,
                errorRatio,
                fmt::join(
                    responseIdxToError
                    | views::transform([](const auto& pair) {
                        return fmt::format("{} -> {}", pair.first, pair.second);
                    }),
                    ", "
                ))};
        }
    }

    for (const auto& response : unpackedResponses) {
        queueValidatorResponse(response, m_simulations, m_blockInfo.dimension);
    }
}

//-------------------------------------------------------------------------

bool SimulationManager::online() const noexcept
{
    return !m_replayMode && !m_netInfo.host.empty() && !m_netInfo.port.empty();
}

//-------------------------------------------------------------------------

bool SimulationManager::warmingUp() const noexcept
{
    return m_simulations.front()->currentTimestamp() < m_gracePeriod;
}

//-------------------------------------------------------------------------

void SimulationManager::writeCommonCheckpoint(const std::filesystem::path& commonFile) const
{
    taosim::serialization::BinaryStream stream;
    msgpack::packer packer{stream};
    taosim::checkpoint::serialization::packCommon(packer, this);

    checkpoint::atomicWrite(commonFile, {stream.data(), stream.size()});
}

//-------------------------------------------------------------------------

std::unique_ptr<SimulationManager> SimulationManager::fromConfig(
    const fs::path& configPath, const fs::path& baseDir)
{
    static constexpr auto ctx = std::source_location::current().function_name();

    pugi::xml_document doc;
    doc.load_file(configPath.c_str());
    fmt::println(" - '{}' loaded successfully", configPath.c_str());
    pugi::xml_node node = xml::rootNode(doc);

    auto mngr = std::make_unique<SimulationManager>();

    mngr->m_blockInfo = [&] -> SimulationBlockInfo {
        static constexpr const char* attrName = "blockCount";
        pugi::xml_attribute attr = node.attribute(attrName);
        const auto threadCount = [&] {
            const auto threadCount = attr.as_uint(1);
            if (threadCount > std::thread::hardware_concurrency()) {
                throw std::runtime_error{fmt::format(
                    "{}: requested thread count ({}) exceeds count available ({})",
                    ctx, threadCount, std::thread::hardware_concurrency()
                )};
            }
            return threadCount;
        }();
        const auto booksNode = node.child("Agents").child("MultiBookExchangeAgent").child("Books");
        if (!booksNode) {
            throw std::runtime_error{fmt::format(
                "{}: missing node 'Agents/MultiBookExchangeAgent/Books'", ctx
            )};
        }
        return {
            .count = threadCount,
            .dimension = booksNode.attribute("instanceCount").as_uint(1)
        };
    }();

    mngr->m_threadPool = std::make_unique<boost::asio::thread_pool>([&] {
        const auto ckptWorkerCount = node.attribute("ckptIntervalInSteps").as_ullong() > 0ull
            ? std::min(node.attribute("ckptNumWorkers").as_uint(1), mngr->m_blockInfo.count)
            : 0u;
        const auto requestedThreadCount = mngr->m_blockInfo.count + ckptWorkerCount;
        const auto maxAllowedThreadCount = std::thread::hardware_concurrency();
        if (requestedThreadCount > maxAllowedThreadCount) {
            throw SimulationError{fmt::format(
                "Requested thread count ({}) exceeds count available ({})",
                requestedThreadCount,
                maxAllowedThreadCount
            )};
        }
        return requestedThreadCount;
    }());

    // See the note beside requestStop() in the header: a signal_set on an io_context that is never
    // run could not fire, so the handler is installed with std::signal.
    std::signal(SIGINT, onStopSignal);
    std::signal(SIGTERM, onStopSignal);

    fmt::println(" - Setting up log directory...");
    mngr->setupLogDir(node, baseDir);

    fmt::println(" - Precomputing fundamental-price covariance factor "
                 "(blocks={}, books/block={})...",
                 mngr->m_blockInfo.count, mngr->m_blockInfo.dimension);
    taosim::process::helpers::initSharedResources(mngr->m_sharedResources, node);

    fmt::println(" - Configuring {} blocks (books/block={})...",
                 mngr->m_blockInfo.count, mngr->m_blockInfo.dimension);
    mngr->m_simulations.reserve(mngr->m_blockInfo.count);
    for (size_t blockIdx = 0; blockIdx < mngr->m_blockInfo.count; ++blockIdx) {
        auto simulation = std::make_unique<Simulation>(
            blockIdx, mngr->m_blockInfo.dimension, mngr->m_logDir, &mngr->m_sharedResources);
        simulation->configure(node);
        mngr->m_simulations.push_back(std::move(simulation));
        printProgress(blockIdx + 1, mngr->m_blockInfo.count, "Configuring blocks");
    }
    fmt::println(" - Block configuration complete.");

    mngr->m_gracePeriod = node.child("Agents")
        .child("MultiBookExchangeAgent")
        .attribute("gracePeriod")
        .as_ullong();

    mngr->m_netInfo = {
        .host = node.attribute("host").as_string(),
        .port = node.attribute("port").as_string(),
        .resolveTimeout = node.attribute("resolveTimeout").as_llong(1),
        .connectTimeout = node.attribute("connectTimeout").as_llong(3),
        .writeTimeout = node.attribute("writeTimeout").as_llong(15),
        .readTimeout = node.attribute("readTimeout").as_llong(60)
    };
    mngr->m_bookStateEndpoint = node.attribute("bookStateEndpoint").as_string("/");
    mngr->m_generalMsgEndpoint = node.attribute("generalMsgEndpoint").as_string("/");

    taosim::util::SLTPDebugger::enabled = node.attribute("sltpDebug").as_bool();


    // Capture the manager by raw pointer, not the local unique_ptr by reference: the
    // slot outlives this factory, and `mngr` is moved out on return (e.g. up-cast to
    // unique_ptr<SimulationOrchestrator>), so a '[&]' capture would dangle.
    mngr->m_stepSignal.connect([m = mngr.get()] {
        for (auto& simulation : m->m_simulations) {
            simulation->exchange()->L3Record().clear();
        }
    });

    if (node.attribute("traceTime").as_bool()) {
        mngr->m_stepSignal.connect([m = mngr.get()] {
            const auto& reprSimu = m->m_simulations.front();
            uint64_t total, seconds, hours, minutes, nanos;
            total = reprSimu->time().current / 1'000'000'000;
            minutes = total / 60;
            seconds = total % 60;
            hours = minutes / 60;
            minutes = minutes % 60;
            nanos = reprSimu->time().current % 1'000'000'000;
            fmt::println("TIME : {:02d}:{:02d}:{:02d}.{:09d}", hours, minutes, seconds, nanos);
        });
    }

    mngr->m_validatorReqMessageQueue = std::make_unique<ipc::PosixMessageQueue>(
        ipc::PosixMessageQueueDesc{.name = s_validatorReqMessageQueueName.data()});
    mngr->m_validatorResMessageQueue = std::make_unique<ipc::PosixMessageQueue>(
        ipc::PosixMessageQueueDesc{.name = s_validatorResMessageQueueName.data()});
    // The queues outlive a killed engine: drop any state or reply it left behind.
    mngr->m_validatorReqMessageQueue->flush();
    mngr->m_validatorResMessageQueue->flush();

    mngr->m_useMessagePack = node.attribute("useMessagePack").as_bool();
    Trade::packRemaining = node.attribute("tradeRemaining").as_bool();

    if (size_t ckptIntervalInSteps = node.attribute("ckptIntervalInSteps").as_ullong()) {
        mngr->m_checkpointManager =
            std::make_unique<checkpoint::CheckpointManager>(checkpoint::CheckpointingDesc{
                .source = mngr.get(),
                .runDir = mngr->m_logDir,
                .intervalInSteps = ckptIntervalInSteps,
                .numLastFilesToKeep = (ptrdiff_t)node.attribute("ckptNumLastFilesToKeep").as_ullong(),
                .measureWallClockTime = node.attribute("ckptMeasureWallClockTime").as_bool()
            });
        // The runner owns the step trigger: drive checkpointing off the per-step signal.
        mngr->m_stepSignal.connect(
            [cm = mngr->m_checkpointManager.get()] { cm->saveCheckpoint(); });
    }

    mngr->m_measureStepWallClockTime = node.attribute("measureStepWallClockTime").as_bool();
    mngr->m_fullDepthPending = node.attribute("fullDepthFirstState").as_bool();
    mngr->m_bookChecksumEvery = node.attribute("bookChecksumEvery").as_uint(0);
    mngr->m_bookChecksumDepth = node.attribute("bookChecksumDepth").as_uint(21);

    return mngr;
}

//-------------------------------------------------------------------------

std::unique_ptr<SimulationManager> SimulationManager::fromCheckpoint(
    const checkpoint::CheckpointToken& ckptToken)
{
    const fs::path runDir = checkpoint::runDirFromToken(ckptToken);
    const fs::path ckptDir = checkpoint::ckptDirFromToken(ckptToken);
    const fs::path configPath = runDir / "config.xml";

    fmt::println("Loading checkpoint {}...", ckptDir.c_str());

    // Common.
    const auto commonCkptFile =
        ckptDir / fmt::format("common{}", checkpoint::CheckpointManager::s_fileExtension);
    std::ifstream ifs{commonCkptFile, std::ios::binary};
    const size_t commonCkptByteSize = fs::file_size(commonCkptFile);
    std::vector<char> commonCkptByteBuffer(commonCkptByteSize);
    ifs.read(commonCkptByteBuffer.data(), commonCkptByteSize);
    msgpack::object_handle commonOh =
        msgpack::unpack(commonCkptByteBuffer.data(), commonCkptByteSize);
    msgpack::object commonObj = commonOh.get();
    checkpoint::requireReadableFormat(commonObj);

    // Blocks.
    std::vector<msgpack::object_handle> blockObjHandles;
    static const std::regex blockCkptPattern{
        fmt::format("^\\d+\\{}$", checkpoint::CheckpointManager::s_fileExtension)};
    const auto blockCkptFilesSorted = filesystem::collectMatchingPaths(
        ckptDir,
        [&](auto&& p) {
            return std::regex_match(p.filename().string(), blockCkptPattern);
        })
        | ranges::actions::sort([](auto&& lhs, auto&& rhs) {
            return std::stoul(lhs.stem().string()) < std::stoul(rhs.stem().string());
        });
    const size_t nBlockFiles = blockCkptFilesSorted.size();
    for (auto&& [blockFileIdx, ckptFile] : views::enumerate(blockCkptFilesSorted)) {
        const size_t ckptByteSize = fs::file_size(ckptFile);
        std::ifstream ifs{ckptFile, std::ios::binary};
        std::vector<char> ckptByteBuffer(ckptByteSize);
        ifs.read(ckptByteBuffer.data(), ckptByteSize);
        blockObjHandles.push_back(msgpack::unpack(ckptByteBuffer.data(), ckptByteSize));
        printProgress(blockFileIdx + 1, nBlockFiles, "Loading blocks");
    }

    fmt::println("Checkpoint loaded successfully; initializing simulation...");

    auto ckptTimestamp = taosim::serialization::msgpackFindMap<Timestamp>(commonObj, "timestamp");
    if (!ckptTimestamp) {
        throw checkpoint::CheckpointError{};
    }

    // Before fromConfig: the simulation's loggers open their current files as they are built.
    checkpoint::setAsideLogsWrittenAfter(runDir, commonObj, *ckptTimestamp);

    pugi::xml_document doc;
    if (pugi::xml_parse_result result = doc.load_file(configPath.c_str()); !result) {
        throw checkpoint::CheckpointError{};
    }
    pugi::xml_node simuNode = xml::rootNode(doc);
    xml::setAttribute(simuNode, "current", *ckptTimestamp);
    const filesystem::TempPath tempConfigPath{"config.xml"};
    doc.save_file(tempConfigPath);

    auto mngr = SimulationManager::fromConfig(tempConfigPath, runDir.parent_path());

    fmt::println("Setting up simulation state according to the checkpoint...");

    checkpoint::setupUsingCkptData(mngr.get(), commonObj, blockObjHandles);

    fmt::println("Load from checkpoint successful.");

    return mngr;
}

//-------------------------------------------------------------------------

std::unique_ptr<SimulationManager> SimulationManager::fromReplay(const replay::ReplayDesc& desc)
{
    static constexpr auto ctx = std::source_location::current().function_name();

    pugi::xml_document doc;
    const fs::path configPath = desc.dir / "config.xml";
    doc.load_file(configPath.c_str());
    fmt::println(" - '{}' loaded successfully", configPath.c_str());
    pugi::xml_node node = xml::rootNode(doc);
    node.attribute("id").set_value(
        fmt::format("{}-replay", desc.dir.filename().c_str()).c_str());
    
    static constexpr const char* replayNodeName = "Replay";
    auto replayLogNode = node.child("Agents")
        .child("MultiBookExchangeAgent")
        .child("Logging")
        .child(replayNodeName);
    if (replayLogNode) {
        replayLogNode.parent().remove_child(replayNodeName);
    }

    auto mngr = std::make_unique<SimulationManager>();

    mngr->m_blockInfo = [&] -> SimulationBlockInfo {
        static constexpr const char* attrName = "blockCount";
        pugi::xml_attribute attr = node.attribute(attrName);
        const auto threadCount = [&] {
            const auto threadCount = attr.as_uint(1);
            if (threadCount > std::thread::hardware_concurrency()) {
                throw std::runtime_error{fmt::format(
                    "{}: requested thread count ({}) exceeds count available ({})",
                    ctx, threadCount, std::thread::hardware_concurrency()
                )};
            }
            return threadCount;
        }();
        const auto booksNode = node.child("Agents").child("MultiBookExchangeAgent").child("Books");
        if (!booksNode) {
            throw std::runtime_error{fmt::format(
                "{}: missing node 'Agents/MultiBookExchangeAgent/Books'",
                ctx
            )};
        }
        return {
            .count = threadCount,
            .dimension = booksNode.attribute("instanceCount").as_uint(1)
        };
    }();
    mngr->m_threadPool = std::make_unique<boost::asio::thread_pool>(mngr->m_blockInfo.count);
    // See the note beside requestStop() in the header: a signal_set on an io_context that is never
    // run could not fire, so the handler is installed with std::signal.
    std::signal(SIGINT, onStopSignal);
    std::signal(SIGTERM, onStopSignal);

    mngr->m_replayManager = std::make_unique<replay::ReplayManager>(
        desc,
        [&](const replay::ReplayDesc& desc) {
            if (desc.bookId && !(*desc.bookId < mngr->m_blockInfo.count * mngr->m_blockInfo.dimension)) {
                throw replay::helpers::ReplayError{"bookId out of range"};
            }
        });

    mngr->setupLogDir(node, desc.dir.parent_path());
    taosim::process::helpers::initSharedResources(mngr->m_sharedResources, node);
    mngr->m_simulations = [&] {
        std::vector<std::unique_ptr<Simulation>> res;
        res.reserve(mngr->m_blockInfo.count);
        for (uint32_t blockIdx{}; blockIdx < mngr->m_blockInfo.count; ++blockIdx) {
            auto simulation = std::make_unique<Simulation>(
                blockIdx, mngr->m_blockInfo.dimension, mngr->m_logDir, &mngr->m_sharedResources, true, desc);
            simulation->configure(node);
            res.push_back(std::move(simulation));
            printProgress(blockIdx + 1, mngr->m_blockInfo.count, "Configuring blocks");
        }
        return res;
    }();

    mngr->m_gracePeriod = node.child("Agents")
        .child("MultiBookExchangeAgent")
        .attribute("gracePeriod")
        .as_ullong();

    if (node.attribute("traceTime").as_bool()) {
        mngr->m_stepSignal.connect([m = mngr.get()] {
            const auto& reprSimu = m->m_simulations.front();
            uint64_t total, seconds, hours, minutes, nanos;
            total = reprSimu->time().current / 1'000'000'000;
            minutes = total / 60;
            seconds = total % 60;
            hours = minutes / 60;
            minutes = minutes % 60;
            nanos = reprSimu->time().current % 1'000'000'000;
            fmt::println("TIME : {:02d}:{:02d}:{:02d}.{:09d}", hours, minutes, seconds, nanos); 
        });
    }

    mngr->m_replayMode = true;

    mngr->m_useMessagePack = node.attribute("useMessagePack").as_bool();
    Trade::packRemaining = node.attribute("tradeRemaining").as_bool();

    return mngr;
}

//-------------------------------------------------------------------------

void SimulationManager::setupLogDir(pugi::xml_node simuNode, const fs::path& baseDir)
{
    const std::string simuId = [&] {
        const std::string specifiedId = simuNode.attribute("id").as_string();
        if (!specifiedId.empty()) return specifiedId;
        using namespace std::chrono;
        const auto dateTimeId = date::format(
            "%Y%m%d_%H%M%S",
            date::make_zoned(
                date::current_zone(), time_point_cast<seconds>(system_clock::now())));
        xml::setAttribute(simuNode, "id", dateTimeId.c_str());
        return dateTimeId;
    }();

    m_logDir = baseDir / simuId;

    fs::create_directories(m_logDir);

    if (const auto configSavePath = m_logDir / "config.xml"; !fs::exists(configSavePath)) {
        pugi::xml_document doc;
        doc.append_copy(simuNode);
        doc.save_file(configSavePath.c_str());
    }
}

//-------------------------------------------------------------------------

rapidjson::Document SimulationManager::makeStateJson() const
{
    const auto& reprSimu = m_simulations.front();

    const auto bookStatePublishMsg = Message::create(
        reprSimu->currentTimestamp(),
        0,
        reprSimu->exchange()->name(),
        reprSimu->proxy()->name(),
        "MULTIBOOK_STATE_PUBLISH",
        MessagePayload::create<BookStateMessagePayload>(makeCollectiveBookStateJson()));

    rapidjson::Document json;
    auto& allocator = json.GetAllocator();
    bookStatePublishMsg->jsonSerialize(json);
    json["payload"].AddMember(
        "notices",
        [&] {
            rapidjson::Document noticesJson{rapidjson::kArrayType, &allocator};
            std::unordered_map<decltype(Message::type), uint32_t> msgTypeToCount{
                { "RESPONSE_DISTRIBUTED_RESET_AGENT", 0 },
                { "ERROR_RESPONSE_DISTRIBUTED_RESET_AGENT", 0 }
            };
            std::set<std::string> lifecycleSeen;
            auto checkGlobalDuplicate = [&](Message::Ptr msg) -> bool {
                const auto payload = std::dynamic_pointer_cast<DistributedAgentResponsePayload>(msg->payload);
                if (payload == nullptr) {
                    // A LIFECYCLE NOTICE IS NOT A RESPONSE, AND DROPPING IT HERE BROKE THE ONE PATH
                    // THAT WAS SUPPOSED TO CARRY IT.
                    //
                    // This guard exists so the reset-dedup below can cast safely. It also silently
                    // removed every notice whose payload is not an agent response -- which is exactly
                    // EVENT_SIMULATION_START (StartSimulationPayload) and EVENT_SIMULATION_END
                    // (EmptyPayload). The consequence is that the fan-out further down, which goes to
                    // the trouble of naming those two payload types and pushing them to EVERY agent,
                    // could never receive one: it has been unreachable since it was written, and so
                    // has NoticePack's EVENT_SIMULATION_END branch.
                    //
                    // Without this, the published state carries an empty notice list for every
                    // agent and the end event reaches only the lifecycle HTTP, so an agent cannot be
                    // told a simulation started or ended by the route every other event takes.
                    //
                    // Let exactly the two lifecycle notices through (isLifecycleNotice, by type and
                    // payload together); anything else that is not a response is dropped, and said so.
                    if (!taosim::simulation::serialization::isLifecycleNotice(msg)) {
                        fmt::println(
                            "PUBLISH : DROPPED A NOTICE OF TYPE '{:.64}' : its payload is not an agent's response",
                            msg->type);
                        return false;
                    }
                    // ONE PER PUBLISH, NOT ONE PER REALIZATION. Every block's proxy queues its own
                    // copy of a global event, so a multi-book wrapper would hand each agent one
                    // identical start and end notice per realization. The agent dispatch calls
                    // onStart inside its notice loop, so that would be one onStart call per block
                    // for a single simulation starting. Deduplicated here, by the same counter this function
                    // already uses for reset notices, which is the thing it is named for.
                    return lifecycleSeen.emplace(msg->type).second;
                }
                auto relevantPayload = [&] {
                    const auto pld = payload->payload;
                    return std::dynamic_pointer_cast<ResetAgentsResponsePayload>(pld) != nullptr
                        || std::dynamic_pointer_cast<ResetAgentsErrorResponsePayload>(pld) != nullptr;
                };
                if (!relevantPayload()) return true;
                auto it = msgTypeToCount.find(msg->type);
                if (it == msgTypeToCount.end()) return true;
                if (it->second > 0) return false;
                it->second++;
                return true;
            };
            for (const auto& [blockIdx, simulation] : views::enumerate(m_simulations)) {
                for (const auto& msg : simulation->proxy()->messages()) {
                    if (!checkGlobalDuplicate(msg)) continue;
                    canonize(msg, blockIdx, m_blockInfo.dimension);
                    rapidjson::Document msgJson{&allocator};
                    msg->jsonSerialize(msgJson);
                    noticesJson.PushBack(msgJson, allocator);
                }
                simulation->proxy()->clearMessages();
            }
            return noticesJson;
        }().Move(),
        allocator);
    
    return json;
}

//-------------------------------------------------------------------------

rapidjson::Document SimulationManager::makeCollectiveBookStateJson() const
{
    auto serialize = [this](rapidjson::Document& json) {
        auto& allocator = json.GetAllocator();
        // Log directory.
        json.AddMember("logDir", rapidjson::Value{m_logDir.c_str(), allocator}, allocator);
        // Books.
        auto serializeBooks = [this](rapidjson::Document& json) {
            json.SetArray();
            auto& allocator = json.GetAllocator();
            for (const auto& [blockIdx, simulation] : views::enumerate(m_simulations)) {
                const auto exchange = simulation->exchange();
                for (const auto& book : exchange->books()) {
                    json.PushBack(
                        [&] {
                            rapidjson::Document bookJson{rapidjson::kObjectType, &allocator};
                            const BookId bookIdCanon = blockIdx * m_blockInfo.dimension + book->id();
                            bookJson.AddMember("bookId", rapidjson::Value{bookIdCanon}, allocator);
                            exchange->L3Record().at(book->id()).jsonSerialize(bookJson, "record");
                            rapidjson::Document bidAskJson{&allocator};
                            book->jsonSerialize(bidAskJson);
                            bookJson.AddMember("bid", bidAskJson["bid"], allocator);
                            bookJson.AddMember("ask", bidAskJson["ask"], allocator);
                            return bookJson;
                        }().Move(),
                        allocator);
                }
            }
        };
        json::serializeHelper(json, "books", serializeBooks);
        // Accounts.
        auto serializeAccounts = [this](rapidjson::Document& json) {
            json.SetObject();
            auto& allocator = json.GetAllocator();
            const auto& reprSimu = m_simulations.front();
            for (AgentId agentId : views::keys(reprSimu->exchange()->accounts())) {
                if (agentId < 0) continue;
                const auto agentIdStr = std::to_string(agentId);
                const char* agentIdCStr = agentIdStr.c_str();
                json.AddMember(
                    rapidjson::Value{agentIdCStr, allocator},
                    rapidjson::Document{rapidjson::kObjectType, &allocator}.Move(),
                    allocator);
                json[agentIdCStr].AddMember("agentId", rapidjson::Value{agentId}, allocator);
                json[agentIdCStr].AddMember("holdings", rapidjson::Document{rapidjson::kArrayType, &allocator}, allocator);
                json[agentIdCStr].AddMember("orders", rapidjson::Document{rapidjson::kArrayType, &allocator}, allocator);
                json[agentIdCStr].AddMember("loans", rapidjson::Document{rapidjson::kArrayType, &allocator}, allocator);
                rapidjson::Document feesJson{rapidjson::kObjectType, &allocator};
                for (const auto& [blockIdx, simulation] : views::enumerate(m_simulations)) {
                    const auto exchange = simulation->exchange();
                    const auto books = exchange->books();
                    const auto& account = exchange->accounts().at(agentId);
                    const auto feePolicy = exchange->clearingManager().feePolicy();
                    for (const auto& book : books) {
                        const BookId bookIdCanon = blockIdx * m_blockInfo.dimension + book->id();
                        json[agentIdCStr]["orders"].PushBack(
                            rapidjson::Document{rapidjson::kArrayType, &allocator}.Move(), allocator);
                        json[agentIdCStr]["holdings"].PushBack(
                            [&] {
                                rapidjson::Document holdingsJson{&allocator};
                                account.at(book->id()).jsonSerialize(holdingsJson);
                                return holdingsJson;
                            }().Move(),
                            allocator);
                        json[agentIdCStr]["loans"].PushBack(
                            [&] {
                                rapidjson::Document loansObjectJson{rapidjson::kObjectType, &allocator};
                                for (const auto& [id, loan] : account.at(book->id()).m_loans) {
                                    rapidjson::Document loanJson{rapidjson::kObjectType, &allocator};
                                    loanJson.AddMember("id", rapidjson::Value{id}, allocator);
                                    loanJson.AddMember("amount", rapidjson::Value{taosim::util::decimal2double(loan.amount())}, allocator);
                                    loanJson.AddMember("currency", rapidjson::Value{
                                        std::to_underlying(loan.direction() == OrderDirection::BUY ? Currency::QUOTE : Currency::BASE)
                                    }, allocator);
                                    loanJson.AddMember("baseCollateral", rapidjson::Value{taosim::util::decimal2double(loan.collateral().base())}, allocator);
                                    loanJson.AddMember("quoteCollateral", rapidjson::Value{taosim::util::decimal2double(loan.collateral().quote())}, allocator);
                                    const auto idStr = std::to_string(id);
                                    const char* idCStr = idStr.c_str();
                                    loansObjectJson.AddMember(rapidjson::Value{idCStr, allocator}, loanJson, allocator);
                                }
                                return loansObjectJson;
                            }().Move(),
                            allocator);
                        json::serializeHelper(
                            feesJson,
                            std::to_string(bookIdCanon).c_str(),
                            [&](rapidjson::Document& feeJson) {
                                feeJson.SetObject();
                                auto& allocator = feeJson.GetAllocator();
                                feeJson.AddMember(
                                    "volume",
                                    rapidjson::Value{util::decimal2double(
                                        feePolicy->agentVolume(book->id(), agentId))},
                                    allocator);
                                const auto rates = feePolicy->getRates(book->id(), agentId);
                                feeJson.AddMember(
                                    "makerFeeRate",
                                    rapidjson::Value{util::decimal2double(rates.maker)},
                                    allocator);
                                feeJson.AddMember(
                                    "takerFeeRate",
                                    rapidjson::Value{util::decimal2double(rates.taker)},
                                    allocator);
                            });
                    }
                }
                json[agentIdCStr].AddMember("fees", feesJson, allocator);
            }
            for (const auto& [blockIdx, simulation] : views::enumerate(m_simulations)) {
                const auto books = simulation->exchange()->books();
                for (const auto& book : books) {
                    const BookId bookIdCanon = blockIdx * m_blockInfo.dimension + book->id();
                    auto serializeSide = [&](OrderDirection side) {
                        const auto& levels =
                            side == OrderDirection::BUY ? book->buyQueue() : book->sellQueue();
                        for (const auto& level : levels) {
                            for (const auto& tick : level) {
                                const auto ctx = books[book->id()]->orderToClientInfo().at(tick->id());
                                if (ctx.agentId < 0) { continue; }
                                const auto agentIdStr = std::to_string(ctx.agentId);
                                const char* agentIdCStr = agentIdStr.c_str();
                                rapidjson::Document orderJson{&allocator};
                                tick->jsonSerialize(orderJson);
                                json::setOptionalMember(orderJson, "clientOrderId", ctx.clientOrderId);
                                json[agentIdCStr]["orders"][bookIdCanon].PushBack(orderJson, allocator);
                            }
                        }
                    };
                    serializeSide(OrderDirection::BUY);
                    serializeSide(OrderDirection::SELL);
                }
            }
        };
        json::serializeHelper(json, "accounts", serializeAccounts);
    };

    rapidjson::Document json{rapidjson::kObjectType};
    serialize(json);
    return json;
}

//-------------------------------------------------------------------------

}  // namespace taosim::simulation

//-------------------------------------------------------------------------
