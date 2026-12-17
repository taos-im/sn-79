/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
// THE STATE AND ITS ANSWER CARRY A NONCE. A missed hand-off left the engine waiting on an answer and
// the validator on a state until the 120 s receive timeout, and nothing told a state sent again from a new one. Each
// state now carries (epoch, seq) in a 24-byte header the validator echoes on its answer; the engine accepts only the
// answer naming the state it sent, and sends an unanswered state again after 15 s, which the validator answers from the
// answer it already wrote. The engine offers the header on its legacy states and uses it once a validator answers with
// one, so either side may be deployed first. Test-only queue names, never the production /taosim-* ones.
#include <taosim/ipc/PosixMessageQueue.hpp>
#include <taosim/simulation/StateHandshake.hpp>
#include <gtest/gtest.h>
#include <msgpack.hpp>
#include <unistd.h>
#include <array>
#include <bit>
#include <chrono>
#include <optional>
#include <span>
#include <string>
#include <thread>

//-------------------------------------------------------------------------

using namespace taosim::simulation;
using taosim::ipc::PosixMessageQueue;
using taosim::ipc::PosixMessageQueueDesc;

//-------------------------------------------------------------------------

namespace
{

std::string testQueueName(const char* role)
{
    return "/taosim-test-handshake-" + std::to_string(::getpid()) + "-" + role;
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

std::optional<size_t> receiveSize(PosixMessageQueue& q)
{
    size_t value{};
    if (q.receive(std::span<char>{std::bit_cast<char*>(&value), sizeof(value)}) == -1) return std::nullopt;
    return value;
}

}  // namespace

//-------------------------------------------------------------------------

TEST(StateHandshake, TheHeaderCarriesTheNonceAheadOfTheMsgpack)
{
    std::array<char, kHandshakeHeaderSize + 1> bytes{};
    writeHandshakeHeader(bytes.data(), StateNonce{.epoch = 0x1122334455667788ull, .seq = 42});
    bytes.back() = static_cast<char>(0x80);

    EXPECT_EQ(std::string(bytes.data(), 4), "TSN1");
    EXPECT_EQ(readHandshakeHeader(bytes), (std::optional{StateNonce{.epoch = 0x1122334455667788ull, .seq = 42}}));
}

TEST(StateHandshake, AnAnswerWithoutTheHeaderHasNoNonce)
{
    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer>{&buf}.pack_map(0);

    EXPECT_EQ(readHandshakeHeader(std::span<const char>{buf.data(), buf.size()}), std::nullopt);
    EXPECT_EQ(readHandshakeHeader(std::span<const char>{}), std::nullopt);
}

TEST(StateHandshake, StatesGoOutLegacyUntilAValidatorAnswersWithTheHeader)
{
    StateHandshake handshake{7};
    const auto first = handshake.next();
    EXPECT_FALSE(handshake.headers()) << "a validator that never answered with the header was sent one";
    EXPECT_EQ(handshake.resendAfter(), std::nullopt) << "a validator without the header would answer a resend twice";

    EXPECT_TRUE(handshake.accept(StateNonce{}, first)) << "the offer's answer, at the zero nonce, was refused";
    EXPECT_TRUE(handshake.headers());
    EXPECT_EQ(handshake.resendAfter(), std::optional<std::chrono::nanoseconds>{kHandshakeResend});
}

TEST(StateHandshake, AValidatorAnsweringWithoutTheHeaderKeepsStatesLegacy)
{
    StateHandshake handshake{7};
    EXPECT_TRUE(handshake.accept(std::nullopt, handshake.next()));
    EXPECT_FALSE(handshake.headers());
}

TEST(StateHandshake, OnlyTheAnswerNamingTheStateSentIsItsAnswer)
{
    StateHandshake handshake{7};
    ASSERT_TRUE(handshake.accept(StateNonce{}, handshake.next()));
    const auto earlier = handshake.next();
    const auto sent = handshake.next();

    EXPECT_EQ(sent, (StateNonce{.epoch = 7, .seq = earlier.seq + 1}));
    EXPECT_FALSE(handshake.accept(earlier, sent)) << "an answer to an earlier state was taken";
    EXPECT_FALSE(handshake.accept(StateNonce{.epoch = 8, .seq = sent.seq}, sent)) << "another engine's answer was taken";
    EXPECT_FALSE(handshake.accept(StateNonce{}, sent)) << "a late answer to an offer was taken";
    EXPECT_TRUE(handshake.accept(sent, sent));
    EXPECT_TRUE(handshake.headers());
}

TEST(StateHandshake, DroppingBackSendsStatesLegacyWithTheOfferUntilAValidatorAnswersItAgain)
{
    StateHandshake handshake{7};
    ASSERT_TRUE(handshake.accept(StateNonce{}, handshake.next()));
    handshake.dropBack();
    EXPECT_FALSE(handshake.headers()) << "a state after the drop-back would carry the header";
    EXPECT_EQ(handshake.resendAfter(), std::nullopt) << "a validator without the header would answer a resend twice";

    EXPECT_TRUE(handshake.accept(std::nullopt, handshake.next())) << "a validator without the header was not taken";
    EXPECT_FALSE(handshake.headers());
    EXPECT_TRUE(handshake.accept(StateNonce{}, handshake.next())) << "the offer's answer was refused after the drop-back";
    EXPECT_TRUE(handshake.headers());
}

TEST(StateHandshake, AfterTheDropBackALateAnswerToTheStateSentWithTheHeaderIsStillItsAnswer)
{
    StateHandshake handshake{7};
    ASSERT_TRUE(handshake.accept(StateNonce{}, handshake.next()));
    const auto earlier = handshake.next();
    const auto sent = handshake.next();
    handshake.dropBack();

    EXPECT_FALSE(handshake.accept(earlier, sent)) << "an answer to an earlier state was taken";
    EXPECT_FALSE(handshake.accept(StateNonce{.epoch = 8, .seq = sent.seq}, sent)) << "another engine's answer was taken";
    EXPECT_FALSE(handshake.headers());
    EXPECT_TRUE(handshake.accept(sent, sent)) << "a slow validator's answer to the state it was sent was refused";
    EXPECT_TRUE(handshake.headers()) << "a validator that answers with the header was kept on legacy states";
}

TEST(StateHandshake, TheResendIntervalIsTheHandshakes)
{
    StateHandshake handshake{7, std::chrono::milliseconds{50}};
    EXPECT_EQ(handshake.resendAfter(), std::nullopt);
    ASSERT_TRUE(handshake.accept(StateNonce{}, handshake.next()));
    EXPECT_EQ(handshake.resendAfter(), std::optional<std::chrono::nanoseconds>{std::chrono::milliseconds{50}});
}

TEST(StateHandshake, EachEngineStartDrawsItsOwnEpoch)
{
    const auto a = StateHandshake::drawEpoch();
    const auto b = StateHandshake::drawEpoch();
    EXPECT_NE(a, 0u);
    EXPECT_NE(b, 0u);
    EXPECT_NE(a, b);
}

TEST(StateHandshake, AStateWhoseAnswerIsLostIsSentAgainAfterTheResendNotTheFullTimeout)
{
    // The full receive timeout is long; the resend is short. The validator answers nothing to the first state, as when
    // its answer or the state itself is lost, and answers the state sent again.
    PosixMessageQueue req{testDesc(testQueueName("req"), std::chrono::seconds{30})};
    PosixMessageQueue res{testDesc(testQueueName("res"), std::chrono::seconds{30})};
    const auto started = std::chrono::steady_clock::now();
    const auto giveUp = [&] { return std::chrono::steady_clock::now() - started > std::chrono::seconds{8}; };
    std::thread validator{[&] {
        int requests = 0;
        size_t value{};
        while (requests < 2 && !giveUp()) {
            const std::span<char> into{std::bit_cast<char*>(&value), sizeof(value)};
            if (req.receiveFor(into, std::chrono::milliseconds{50}) != -1) ++requests;
        }
        if (requests == 2) sendSize(res, 333);
    }};

    std::vector<std::string> retries;
    const auto reply = taosim::ipc::sendAndAwaitReply(
        req, res, 222, giveUp,
        [&](std::string_view what) { retries.emplace_back(what); },
        std::chrono::milliseconds{20}, {}, std::chrono::milliseconds{200});
    const auto waited = std::chrono::steady_clock::now() - started;
    validator.join();

    EXPECT_EQ(reply, std::optional<size_t>{333});
    EXPECT_EQ(retries, std::vector<std::string>{"receive"}) << "the state was not sent again exactly once";
    EXPECT_LT(waited, std::chrono::seconds{5}) << "the engine waited for the full receive timeout";
}

//-------------------------------------------------------------------------
