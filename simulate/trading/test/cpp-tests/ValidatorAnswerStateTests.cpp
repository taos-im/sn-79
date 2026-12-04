// SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
// SPDX-License-Identifier: MIT
//
// The validator names the state it answers in the answer's "answers" member (the state's timestamp).
// When a round outlasts the engine's reply timeout the engine sends the state again, the validator
// answers the original and the resend, and without this the second answer was taken as the answer
// to the next state: the two then ran one state apart, the validator answering a state twice and
// never reading the next. An answer that names another state is not the answer to this one; an
// answer that names none (an older validator) is taken, as before.

#include <taosim/simulation/util.hpp>

#include <gtest/gtest.h>
#include <msgpack.hpp>

#include <cstdint>
#include <string>

namespace
{

msgpack::object_handle answer(auto&& packAnswers, bool withAnswers = true)
{
    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer> pk{buf};
    pk.pack_map(withAnswers ? 2 : 1);
    pk.pack(std::string{"responses"});
    pk.pack_array(0);
    if (withAnswers) {
        pk.pack(std::string{"answers"});
        packAnswers(pk);
    }
    return msgpack::unpack(buf.data(), buf.size());
}

}  // namespace

TEST(ValidatorAnswerState, AnAnswerNamingThePublishedStateIsItsAnswer)
{
    auto oh = answer([](auto& pk) { pk.pack(uint64_t{1'000'000'000'000}); });
    EXPECT_TRUE(taosim::simulation::answersState(oh.get(), 1'000'000'000'000));
}

TEST(ValidatorAnswerState, AnAnswerNamingAnEarlierStateIsNotItsAnswer)
{
    auto oh = answer([](auto& pk) { pk.pack(uint64_t{1'000'000'000'000}); });
    EXPECT_FALSE(taosim::simulation::answersState(oh.get(), 1'001'000'000'000));
}

TEST(ValidatorAnswerState, AnAnswerNamingNoStateIsTakenAsBefore)
{
    auto oh = answer([](auto&) {}, false);
    EXPECT_TRUE(taosim::simulation::answersState(oh.get(), 1'001'000'000'000));
}

TEST(ValidatorAnswerState, AMalformedNameIsTakenAsNoName)
{
    auto text = answer([](auto& pk) { pk.pack(std::string{"54280000000000"}); });
    EXPECT_TRUE(taosim::simulation::answersState(text.get(), 1'001'000'000'000));
    auto negative = answer([](auto& pk) { pk.pack(int64_t{-1}); });
    EXPECT_TRUE(taosim::simulation::answersState(negative.get(), 1'001'000'000'000));
}

TEST(ValidatorAnswerState, AMalformedNameIsLoggedWithItsType)
{
    // taken as before, so the check is off for that answer, but no longer without a trace
    auto text = answer([](auto& pk) { pk.pack(std::string{"54280000000000"}); });
    testing::internal::CaptureStdout();
    EXPECT_TRUE(taosim::simulation::answersState(text.get(), 1'001'000'000'000));
    const auto said = testing::internal::GetCapturedStdout();
    EXPECT_NE(said.find("'answers'"), std::string::npos) << said;
    EXPECT_NE(said.find("STR"), std::string::npos) << said;

    auto named = answer([](auto& pk) { pk.pack(uint64_t{1'001'000'000'000}); });
    testing::internal::CaptureStdout();
    EXPECT_TRUE(taosim::simulation::answersState(named.get(), 1'001'000'000'000));
    EXPECT_EQ(testing::internal::GetCapturedStdout(), "");
}

TEST(ValidatorAnswerState, ANonMapAnswerIsTakenAsBefore)
{
    msgpack::sbuffer buf;
    msgpack::packer<msgpack::sbuffer> pk{buf};
    pk.pack_array(0);
    auto oh = msgpack::unpack(buf.data(), buf.size());
    EXPECT_TRUE(taosim::simulation::answersState(oh.get(), 1));
}
