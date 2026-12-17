/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
// THE WAIT FOR A STATE'S ANSWER IS ONE CHECK FOR BOTH RUN MODES. SimulationManager and the
// multi-asset orchestrator hand AnswerWait::take to sendAndAwaitReply as its accept, so these
// tests drive the production check: the answer read from a real SHM, the state's timestamp, the
// nonce once states carry the handshake header, and an ask for every account in full that an
// answer dropped as another state's carried, which the validator makes only once. And the send:
// a state carrying the header that is answered without it goes out again at once without it, and
// the first answer naming no state after that is dropped.
// Test-only queue and SHM names, never the production /taosim-* ones.
#include <taosim/ipc/PosixMessageQueue.hpp>
#include <taosim/simulation/StateHandshake.hpp>
#include <taosim/simulation/ValidatorAnswer.hpp>

#include <boost/interprocess/mapped_region.hpp>
#include <boost/interprocess/shared_memory_object.hpp>
#include <gtest/gtest.h>
#include <msgpack.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

extern "C" {
#include <unistd.h>
}

//-------------------------------------------------------------------------

using namespace taosim::simulation;
using taosim::ipc::PosixMessageQueue;
using taosim::ipc::PosixMessageQueueDesc;

//-------------------------------------------------------------------------

namespace
{

constexpr Timestamp kPublished = 15'000'000'000;

std::string testName(const char* role)
{
    return "taosim-test-answer-wait-" + std::to_string(::getpid()) + "-" + role;
}

struct AnswerDesc
{
    std::optional<Timestamp> answers;
    bool fullAccounts{};
    std::optional<StateNonce> nonce;
};

// An answer as the validator writes it: the header when it carries a nonce, then the msgpack map.
std::vector<char> makeAnswer(const AnswerDesc& desc)
{
    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer> packer{buf};
    packer.pack_map(1u + (desc.answers ? 1u : 0u) + (desc.fullAccounts ? 1u : 0u));
    if (desc.answers) {
        packer.pack(std::string{"answers"});
        packer.pack(*desc.answers);
    }
    if (desc.fullAccounts) {
        packer.pack(std::string{"fullAccounts"});
        packer.pack(true);
    }
    packer.pack(std::string{"responses"});
    packer.pack_array(0);

    const auto headerSize = desc.nonce ? kHandshakeHeaderSize : 0uz;
    std::vector<char> bytes(headerSize + buf.size());
    if (desc.nonce) {
        writeHandshakeHeader(bytes.data(), *desc.nonce);
    }
    std::memcpy(bytes.data() + headerSize, buf.data(), buf.size());
    return bytes;
}

// An SHM under a test-only name, the validator's answers or the engine's states, removed when the test ends.
class TestShm
{
public:
    explicit TestShm(const char* role = "responses") : m_name{testName(role)} {}
    ~TestShm() noexcept { boost::interprocess::shared_memory_object::remove(m_name.c_str()); }

    [[nodiscard]] std::string_view name() const noexcept { return m_name; }

    // Writes `bytes` and returns its size, the value the queue carries.
    size_t write(std::span<const char> bytes)
    {
        using namespace boost::interprocess;
        shared_memory_object shm{open_or_create, m_name.c_str(), read_write};
        shm.truncate(static_cast<boost::interprocess::offset_t>(bytes.size()));
        mapped_region region{shm, read_write};
        std::memcpy(region.get_address(), bytes.data(), bytes.size());
        return bytes.size();
    }

    // The first `size` bytes, as the validator reads the state its request announces.
    [[nodiscard]] std::vector<char> read(size_t size) const
    {
        using namespace boost::interprocess;
        const shared_memory_object shm{open_only, m_name.c_str(), read_only};
        const mapped_region region{shm, read_only};
        const auto* base = static_cast<const char*>(region.get_address());
        return {base, base + std::min(size, region.get_size())};
    }

private:
    std::string m_name;
};

// A state as the engine packs it, which offers the handshake header: {"timestamp": kPublished, "tsn": 1}.
[[nodiscard]] std::vector<char> makeState()
{
    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer> packer{buf};
    packer.pack_map(2);
    packer.pack(std::string{"timestamp"});
    packer.pack(kPublished);
    packer.pack(std::string{"tsn"});
    packer.pack(1);
    return {buf.data(), buf.data() + buf.size()};
}

// The state `body` behind the handshake header carrying `nonce`.
[[nodiscard]] std::vector<char> withHeader(StateNonce nonce, std::span<const char> body)
{
    std::vector<char> bytes(kHandshakeHeaderSize + body.size());
    writeHandshakeHeader(bytes.data(), nonce);
    std::ranges::copy(body, bytes.begin() + kHandshakeHeaderSize);
    return bytes;
}

[[nodiscard]] bool offersTheHeader(std::span<const char> body)
{
    const auto oh = msgpack::unpack(body.data(), body.size());
    for (const auto& [k, val] : oh.get().via.map) {
        if (k.as<std::string_view>() == "tsn") return val.as<int>() == 1;
    }
    return false;
}

PosixMessageQueueDesc testDesc(const std::string& name, std::chrono::nanoseconds timeout)
{
    PosixMessageQueueDesc desc{.name = name};
    desc.timeout = std::optional<size_t>{static_cast<size_t>(timeout.count())};
    return desc;
}

bool sendSize(PosixMessageQueue& q, size_t value)
{
    return q.send(std::span<const char>{std::bit_cast<const char*>(&value), sizeof(value)});
}

[[nodiscard]] std::optional<Timestamp> answered(const std::optional<ValidatorAnswer>& answer)
{
    if (!answer) return std::nullopt;
    const auto& obj = answer->oh.get();
    for (const auto& [k, val] : obj.via.map) {
        auto key = k.as<std::string_view>();
        if (key == "answers") {
            return val.as<Timestamp>();
        }
    }
    return std::nullopt;
}

}  // namespace

//-------------------------------------------------------------------------

TEST(AnswerWait, TakesTheAnswerNamingTheStateSent)
{
    TestShm shm;
    StateHandshake handshake{7};
    const auto sent = handshake.next();
    AnswerWait wait{shm.name(), handshake, kPublished, sent};

    EXPECT_TRUE(wait.take(shm.write(makeAnswer({.answers = kPublished}))));
    EXPECT_EQ(answered(wait.answer()), kPublished);
    EXPECT_FALSE(wait.droppedAskedFullAccounts());
}

TEST(AnswerWait, AnAnswerNamingAnotherStateIsDroppedWithItsAskForEveryAccountKept)
{
    TestShm shm;
    StateHandshake handshake{7};
    AnswerWait wait{shm.name(), handshake, kPublished, handshake.next()};

    const auto stale = makeAnswer({.answers = kPublished - 1'000'000'000, .fullAccounts = true});
    EXPECT_FALSE(wait.take(shm.write(stale)));
    EXPECT_FALSE(wait.answer().has_value());
    EXPECT_TRUE(wait.droppedAskedFullAccounts());

    EXPECT_TRUE(wait.take(shm.write(makeAnswer({.answers = kPublished}))));
    EXPECT_EQ(answered(wait.answer()), kPublished);
    EXPECT_TRUE(wait.droppedAskedFullAccounts()) << "the taken answer cleared the dropped one's ask";
}

TEST(AnswerWait, ADroppedAnswerWithoutTheAskKeepsNone)
{
    TestShm shm;
    StateHandshake handshake{7};
    AnswerWait wait{shm.name(), handshake, kPublished, handshake.next()};

    EXPECT_FALSE(wait.take(shm.write(makeAnswer({.answers = kPublished + 1}))));
    EXPECT_FALSE(wait.droppedAskedFullAccounts());
}

TEST(AnswerWait, OnceStatesCarryTheHeaderAnAnswerToAnotherNonceIsDropped)
{
    TestShm shm;
    StateHandshake handshake{7};
    // The validator answers an offer at the zero nonce, so states carry the header from then on.
    ASSERT_TRUE(handshake.accept(StateNonce{}, handshake.next()));
    ASSERT_TRUE(handshake.headers());
    const auto sent = handshake.next();
    AnswerWait wait{shm.name(), handshake, kPublished, sent};

    const auto other = StateNonce{.epoch = sent.epoch, .seq = sent.seq - 1};
    EXPECT_FALSE(wait.take(shm.write(makeAnswer(
        {.answers = kPublished, .fullAccounts = true, .nonce = other}))));
    EXPECT_TRUE(wait.droppedAskedFullAccounts());
    EXPECT_TRUE(wait.take(shm.write(makeAnswer({.answers = kPublished, .nonce = sent}))));
    EXPECT_EQ(answered(wait.answer()), kPublished);
}

TEST(AnswerWait, WhileStatesCarryTheHeaderAnAnswerWithoutItDropsThemBackWithItsAskKept)
{
    TestShm shm;
    StateHandshake handshake{7};
    ASSERT_TRUE(handshake.accept(StateNonce{}, handshake.next()));
    AnswerWait wait{shm.name(), handshake, kPublished, handshake.next()};

    // As the deployed 0.6.9 answers a state it cannot decode.
    EXPECT_TRUE(wait.take(shm.write(makeAnswer({.fullAccounts = true})))) << "the wait went on";
    EXPECT_FALSE(wait.answer().has_value()) << "the answer to a state the validator could not read was taken";
    EXPECT_FALSE(handshake.headers());
    EXPECT_TRUE(wait.droppedAskedFullAccounts());
}

TEST(AnswerWait, AnAnswerWithoutTheHeaderNamingTheStateDropsStatesBackToo)
{
    TestShm shm;
    StateHandshake handshake{7};
    ASSERT_TRUE(handshake.accept(StateNonce{}, handshake.next()));
    AnswerWait wait{shm.name(), handshake, kPublished, handshake.next()};

    EXPECT_TRUE(wait.take(shm.write(makeAnswer({.answers = kPublished}))));
    EXPECT_FALSE(wait.answer().has_value());
    EXPECT_FALSE(handshake.headers());
}

TEST(AnswerWait, AnAnswerAtTheZeroNonceSwitchesStatesToTheHeader)
{
    TestShm shm;
    StateHandshake handshake{7};
    AnswerWait wait{shm.name(), handshake, kPublished, handshake.next()};

    EXPECT_TRUE(wait.take(shm.write(makeAnswer({.answers = kPublished, .nonce = StateNonce{}}))));
    EXPECT_TRUE(handshake.headers());
}

TEST(AnswerWait, AnAnswerThatDoesNotUnpackEndsTheWaitUnanswered)
{
    TestShm shm;
    StateHandshake handshake{7};
    AnswerWait wait{shm.name(), handshake, kPublished, handshake.next()};

    // A map announcing one member that is not there.
    const std::vector<char> truncated{static_cast<char>(0x81)};
    EXPECT_TRUE(wait.take(shm.write(truncated)));
    EXPECT_FALSE(wait.answer().has_value());
}

//-------------------------------------------------------------------------
// The production accept through sendAndAwaitReply on real queues: the validator first answers
// with a stale answer that asks for every account, then with the state's own. The wait drops the
// first, retries as "stale", takes the second, and keeps the first one's ask.

TEST(AnswerWait, ThroughTheQueuesAStaleAnswerIsDroppedAndTheStatesOwnTaken)
{
    TestShm shm;
    PosixMessageQueue req{testDesc("/" + testName("req"), std::chrono::seconds{5})};
    PosixMessageQueue res{testDesc("/" + testName("res"), std::chrono::seconds{5})};
    StateHandshake handshake{7};
    AnswerWait wait{shm.name(), handshake, kPublished, handshake.next()};

    const auto started = std::chrono::steady_clock::now();
    auto giveUp = [&] {
        return std::chrono::steady_clock::now() - started > std::chrono::seconds{8};
    };
    std::atomic_bool staleSeen{false};
    std::thread validator{[&] {
        size_t request{};
        const std::span<char> into{std::bit_cast<char*>(&request), sizeof(request)};
        while (req.receiveFor(into, std::chrono::milliseconds{50}) == -1) {
            if (giveUp()) return;
        }
        const auto stale = makeAnswer({.answers = kPublished - 1, .fullAccounts = true});
        sendSize(res, shm.write(stale));
        // The SHM is the engine's to read until it has dropped the stale answer.
        while (!staleSeen.load() && !giveUp()) {
            std::this_thread::sleep_for(std::chrono::milliseconds{5});
        }
        sendSize(res, shm.write(makeAnswer({.answers = kPublished})));
    }};

    std::vector<std::string> retries;
    const auto reply = taosim::ipc::sendAndAwaitReply(
        req, res, 222, giveUp,
        [&](std::string_view what) {
            retries.emplace_back(what);
            if (what == "stale") staleSeen.store(true);
        },
        std::chrono::milliseconds{20},
        [&wait](size_t bytes) { return wait.take(bytes); },
        handshake.resendAfter());
    validator.join();

    ASSERT_TRUE(reply.has_value());
    EXPECT_EQ(retries, std::vector<std::string>{"stale"});
    EXPECT_EQ(answered(wait.answer()), kPublished);
    EXPECT_TRUE(wait.droppedAskedFullAccounts());
}

//-------------------------------------------------------------------------
// THE STATE CARRYING THE HEADER AND A VALIDATOR THAT CANNOT READ IT. AnswerWait::await on real
// queues as both run modes call it, the state written to a test SHM and written again without the
// header by writeWithoutHeader on the engine's own mapping when the wait drops back. The validator
// below reads each state its request announces and answers as each test says. Resends are 200 ms
// apart, legacy states wait the queues' 500 ms.

namespace
{

// A state the validator read: its nonce when it carried the header, and its body.
struct Frame
{
    std::optional<StateNonce> nonce;
    std::vector<char> body;
};

// Sends an answer as the validator does: written to the responses SHM, its size to the response queue.
using Respond = std::function<void(std::span<const char> answer)>;
// How the validator answers a state it read, through `respond` as many times as it answers; not at all: it does not.
using Answering = std::function<void(const Frame& frame, const Respond& respond)>;

// Reads each state the request queue announces from `state`, splitting off the header as a validator that reads it
// does, and answers as `answering` says, until stopped. Returns the states read.
[[nodiscard]] std::vector<Frame> serve(
    std::stop_token stop,
    PosixMessageQueue& req,
    PosixMessageQueue& res,
    const TestShm& state,
    TestShm& responses,
    const Answering& answering)
{
    std::vector<Frame> frames;
    size_t request{};
    const std::span<char> into{std::bit_cast<char*>(&request), sizeof(request)};
    auto respond = [&](std::span<const char> answer) { sendSize(res, responses.write(answer)); };
    while (!stop.stop_requested()) {
        if (req.receiveFor(into, std::chrono::milliseconds{10}) == -1) continue;
        const auto bytes = state.read(request);
        const auto nonce = readHandshakeHeader(bytes);
        const auto body = std::span{bytes}.subspan(nonce ? kHandshakeHeaderSize : 0uz);
        frames.push_back({.nonce = nonce, .body = {body.begin(), body.end()}});
        answering(frames.back(), respond);
    }
    return frames;
}

}  // namespace

class LegacyFallback : public testing::Test
{
protected:
    struct Published
    {
        std::optional<size_t> reply;
        std::optional<Timestamp> answers;
        bool droppedAskedFullAccounts{};
        std::vector<Frame> frames;
    };

    PosixMessageQueue req{testDesc("/" + testName("req"), std::chrono::milliseconds{500})};
    PosixMessageQueue res{testDesc("/" + testName("res"), std::chrono::milliseconds{500})};
    TestShm state{"state"};
    TestShm responses;
    StateHandshake handshake{7, std::chrono::milliseconds{200}};
    const std::vector<char> body = makeState();
    bool rewritten{};

    // The validator answers the offer with the header, so states carry it from the next one.
    void answerTheOffer() { ASSERT_TRUE(handshake.accept(StateNonce{}, handshake.next())); }

    // The waits that ran out with no answer taken, and the answers dropped, as the engine saw them.
    [[nodiscard]] int32_t timeouts() const noexcept { return m_timeouts.load(); }
    [[nodiscard]] int32_t dropped() const noexcept { return m_dropped.load(); }

    // Waits until `condition` holds, or a second has passed; whether it holds.
    [[nodiscard]] static bool waitUntil(const std::function<bool()>& condition)
    {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds{1};
        while (!condition()) {
            if (std::chrono::steady_clock::now() > until) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds{2});
        }
        return true;
    }

    // Publishes the state as the engine does, with the header when the handshake has it, and waits for its answer
    // while the validator answers as `answering` says; `stop` is the engine's stop.
    Published publish(const Answering& answering, const std::function<bool()>& stop = {})
    {
        using namespace boost::interprocess;
        const auto sent = handshake.next();
        const auto request = state.write(handshake.headers() ? withHeader(sent, body) : body);
        shared_memory_object shm{open_only, std::string{state.name()}.c_str(), read_write};
        mapped_region region{shm, read_write};
        AnswerWait wait{responses.name(), handshake, kPublished, sent};
        const auto started = std::chrono::steady_clock::now();
        std::vector<Frame> frames;
        std::jthread validator{[&](std::stop_token token) {
            frames = serve(token, req, res, state, responses, answering);
        }};
        const auto reply = wait.await(
            req, res, request,
            [&] {
                return (stop && stop()) || std::chrono::steady_clock::now() - started > std::chrono::seconds{8};
            },
            [this](std::string_view what) {
                if (what == "receive") ++m_timeouts;
                if (what == "stale") ++m_dropped;
            },
            [&] {
                rewritten = true;
                return writeWithoutHeader(shm, static_cast<char*>(region.get_address()), body);
            },
            std::chrono::milliseconds{10});
        validator.request_stop();
        validator.join();
        return {
            .reply = reply,
            .answers = answered(wait.answer()),
            .droppedAskedFullAccounts = wait.droppedAskedFullAccounts(),
            .frames = std::move(frames)
        };
    }

    // Whether the states read were the state with the header, sent again, and then without it: each but the last
    // carried it, the last did not, and every one was the state.
    [[nodiscard]] testing::AssertionResult droppedBack(std::span<const Frame> frames) const
    {
        if (frames.size() < 2) return testing::AssertionFailure() << frames.size() << " states read";
        for (const auto& frame : frames.first(frames.size() - 1)) {
            if (!frame.nonce) return testing::AssertionFailure() << "a state before the last went out without the header";
            if (frame.body != body) return testing::AssertionFailure() << "a state with the header is another state";
        }
        if (frames.back().nonce) return testing::AssertionFailure() << "the last state went out with the header";
        if (frames.back().body != body) return testing::AssertionFailure() << "the state without the header is another";
        if (!offersTheHeader(frames.back().body)) return testing::AssertionFailure() << "it does not offer the header";
        return testing::AssertionSuccess();
    }

    // Whether every state read was the state, with the header when `headed`.
    [[nodiscard]] testing::AssertionResult sentAs(std::span<const Frame> frames, bool headed) const
    {
        if (frames.empty()) return testing::AssertionFailure() << "no state read";
        for (const auto& frame : frames) {
            if (frame.nonce.has_value() != headed) {
                return testing::AssertionFailure() << "a state went out " << (headed ? "without" : "with") << " the header";
            }
            if (frame.body != body) return testing::AssertionFailure() << "a state read is another state";
        }
        return testing::AssertionSuccess();
    }

private:
    std::atomic<int32_t> m_timeouts{};
    std::atomic<int32_t> m_dropped{};
};

TEST_F(LegacyFallback, AHeadedStateAnsweredWithoutTheHeaderGoesOutAgainWithoutItAtOnce)
{
    // A validator rolled back to a release before the header, as the deployed 0.6.9: a state carrying it fails its
    // decode and is answered empty without the header; a state without it is answered.
    answerTheOffer();
    const auto published = publish([](const Frame& frame, const Respond& respond) {
        respond(frame.nonce ? makeAnswer({}) : makeAnswer({.answers = kPublished}));
    });

    ASSERT_TRUE(published.reply.has_value());
    EXPECT_EQ(published.answers, kPublished);
    EXPECT_EQ(timeouts(), 0) << "the drop-back waited for a resend";
    EXPECT_TRUE(rewritten);
    EXPECT_TRUE(droppedBack(published.frames));
    EXPECT_FALSE(handshake.headers()) << "the states after it would go out with the header";
}

TEST_F(LegacyFallback, AValidatorAnsweringTheOfferAfterTheDropBackSwitchesStatesBackToTheHeader)
{
    // The validator that could not read the header is replaced by one that reads it, which answers the state without
    // the header at the zero nonce, answering the offer.
    answerTheOffer();
    const auto published = publish([](const Frame& frame, const Respond& respond) {
        respond(frame.nonce ? makeAnswer({}) : makeAnswer({.answers = kPublished, .nonce = StateNonce{}}));
    });

    ASSERT_TRUE(published.reply.has_value());
    EXPECT_EQ(published.answers, kPublished);
    EXPECT_TRUE(droppedBack(published.frames));
    EXPECT_TRUE(handshake.headers()) << "a validator that reads the header was kept on legacy states";
}

TEST_F(LegacyFallback, ASlowValidatorThatReadsTheHeaderIsSentTheStateAgainWithItHoweverLongItTakes)
{
    answerTheOffer();
    const auto published = publish([this](const Frame& frame, const Respond& respond) {
        if (timeouts() >= 5) respond(makeAnswer({.answers = kPublished, .nonce = frame.nonce}));
    });

    ASSERT_TRUE(published.reply.has_value());
    EXPECT_EQ(published.answers, kPublished);
    EXPECT_EQ(timeouts(), 5);
    EXPECT_FALSE(rewritten) << "the state was written again without the header";
    EXPECT_TRUE(sentAs(published.frames, true));
    EXPECT_TRUE(handshake.headers());
}

TEST_F(LegacyFallback, AStateWithoutTheHeaderIsSentAgainUnchangedHoweverLongItGoesUnanswered)
{
    const auto published = publish([this](const Frame&, const Respond& respond) {
        if (timeouts() >= 4) respond(makeAnswer({.answers = kPublished}));
    });

    ASSERT_TRUE(published.reply.has_value());
    EXPECT_EQ(published.answers, kPublished);
    EXPECT_EQ(timeouts(), 4);
    EXPECT_TRUE(sentAs(published.frames, false));
    EXPECT_FALSE(rewritten);
    EXPECT_FALSE(handshake.headers());
}

TEST_F(LegacyFallback, AStopWhileTheStateWithTheHeaderGoesUnansweredSendsNothingWithoutIt)
{
    answerTheOffer();
    const auto published = publish([](const Frame&, const Respond&) {}, [this] { return timeouts() >= 2; });

    EXPECT_FALSE(published.reply.has_value());
    EXPECT_FALSE(rewritten);
    EXPECT_TRUE(sentAs(published.frames, true));
    EXPECT_TRUE(handshake.headers()) << "a stop dropped states back to legacy";
}

TEST_F(LegacyFallback, AStopAsTheAnswerWithoutTheHeaderLandsSendsNothingWithoutIt)
{
    answerTheOffer();
    std::atomic_bool answered{false};
    const auto published = publish(
        [&answered](const Frame& frame, const Respond& respond) {
            if (!frame.nonce) return;
            answered.store(true);
            respond(makeAnswer({}));
        },
        [&answered] { return answered.load(); });

    EXPECT_FALSE(published.reply.has_value());
    EXPECT_FALSE(rewritten) << "the state was written again without the header for an engine that is stopping";
    EXPECT_TRUE(sentAs(published.frames, true));
}

TEST_F(LegacyFallback, TheAskForEveryAccountInTheAnswerWithoutTheHeaderIsKeptAcrossTheDropBack)
{
    // The deployed 0.6.9 answers a state it cannot read asking for every account in full; the state without the header
    // is answered without the ask.
    answerTheOffer();
    const auto published = publish([](const Frame& frame, const Respond& respond) {
        respond(frame.nonce ? makeAnswer({.fullAccounts = true}) : makeAnswer({.answers = kPublished}));
    });

    ASSERT_TRUE(published.reply.has_value());
    EXPECT_EQ(published.answers, kPublished);
    EXPECT_TRUE(rewritten);
    EXPECT_TRUE(published.droppedAskedFullAccounts) << "the ask was lost with the answer that dropped states back";
}

TEST_F(LegacyFallback, ALateAnswerNamingNoStateAfterTheDropBackIsDropped)
{
    // The validator took another copy with the header off the queue before the copy without it went out: its answer to
    // that, naming no state, lands ahead of the answer to the copy without it.
    answerTheOffer();
    const auto published = publish([this](const Frame& frame, const Respond& respond) {
        respond(makeAnswer({}));
        if (frame.nonce) return;
        ASSERT_TRUE(waitUntil([this] { return dropped() >= 1; }));
        respond(makeAnswer({.answers = kPublished}));
    });

    ASSERT_TRUE(published.reply.has_value());
    EXPECT_EQ(published.answers, kPublished) << "the late answer to the state with the header was taken";
    EXPECT_EQ(dropped(), 1);
}

TEST_F(LegacyFallback, OnlyTheFirstAnswerNamingNoStateAfterTheDropBackIsDropped)
{
    // A validator that cannot read the state without the header either answers it naming no state, each time.
    answerTheOffer();
    const auto published = publish([this](const Frame& frame, const Respond& respond) {
        respond(makeAnswer({}));
        if (frame.nonce) return;
        ASSERT_TRUE(waitUntil([this] { return dropped() >= 1; }));
        respond(makeAnswer({}));
    });

    ASSERT_TRUE(published.reply.has_value()) << "the run waits on a validator that cannot read the state";
    EXPECT_EQ(published.answers, std::nullopt);
    EXPECT_EQ(dropped(), 1);
}

TEST(AnswerWait, WithoutTheHeaderAnAnswerNamingNoStateIsTaken)
{
    TestShm shm;
    StateHandshake handshake{7};
    AnswerWait wait{shm.name(), handshake, kPublished, handshake.next()};

    EXPECT_TRUE(wait.take(shm.write(makeAnswer({})))) << "an answer naming no state was dropped with no drop-back";
}

TEST(WriteWithoutHeader, TheStateIsTheBodyAlone)
{
    TestShm state{"state"};
    const auto body = makeState();
    const auto headed = withHeader(StateNonce{.epoch = 7, .seq = 1}, body);
    ASSERT_EQ(state.write(headed), headed.size());

    using namespace boost::interprocess;
    shared_memory_object shm{open_only, std::string{state.name()}.c_str(), read_write};
    mapped_region region{shm, read_write};
    EXPECT_EQ(writeWithoutHeader(shm, static_cast<char*>(region.get_address()), body), body.size());

    // Read as the validator reads it, through a mapping of its own.
    EXPECT_EQ(state.read(headed.size()), body);
}

//-------------------------------------------------------------------------
