/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <taosim/ipc/PosixMessageQueue.hpp>
#include <taosim/simulation/StateHandshake.hpp>
#include "Timestamp.hpp"

#include <boost/interprocess/mapped_region.hpp>
#include <boost/interprocess/shared_memory_object.hpp>
#include <msgpack.hpp>

#include <chrono>
#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <string_view>

//-------------------------------------------------------------------------

namespace taosim::simulation
{

// The validator's answer in the responses SHM, mapped and unpacked. The mapping is kept with
// the unpacked object, whose strings may point into it.
struct ValidatorAnswer
{
    boost::interprocess::shared_memory_object shm;
    boost::interprocess::mapped_region region;
    msgpack::object_handle oh;
    // The nonce of the state it answers, when it carries the handshake header.
    std::optional<StateNonce> nonce;
};

// The answer `bytes` long in the SHM `shmName`, its handshake header split off; none when it
// does not unpack.
[[nodiscard]] std::optional<ValidatorAnswer> readValidatorAnswer(
    std::string_view shmName, size_t bytes);

// Whether an answer asks for every account in full in the next publish ("fullAccounts": true,
// dirtyAccountsOnly).
[[nodiscard]] bool asksFullAccounts(const msgpack::object& answer) noexcept;

//-------------------------------------------------------------------------
// THE WAIT FOR A STATE'S ANSWER, one for both run modes: take() is sendAndAwaitReply's accept.
// An answer is this state's when it names the state's timestamp (or names none) and, once
// states carry the handshake header, the state's nonce; any other is dropped and the wait goes
// on. An answer that does not unpack ends the wait unanswered.
//
// A DROPPED ANSWER'S ASK FOR EVERY ACCOUNT IN FULL IS KEPT. The validator asks once
// (engines/simulation.py), so an answer dropped as another state's would take the ask with it
// and the validator would go on without the accounts it lacks. The caller honours the kept ask
// as it does the taken answer's own, after accountsDelivered, which clears it.
//
// A STATE CARRYING THE HANDSHAKE HEADER ANSWERED WITHOUT IT GOES OUT AGAIN AT ONCE WITHOUT IT.
// Every answer of a validator that reads the header carries it, so the answer is from a
// release before the header, which could not read the state: the deployed 0.6.9 answers a frame it
// cannot decode, after its alert, naming no state and asking for every account in full. That answer
// is not taken, its ask is kept, and the state goes out without the header, its body still offering
// it, as do the states after it until a validator answers the offer with the header. A validator
// that reads the header and is slow is sent the state again with it, however long it takes.
//
// AFTER THE DROP-BACK THE FIRST ANSWER WITHOUT THE HEADER NAMING NO STATE IS DROPPED. The validator
// may have taken a copy with the header off the queue before the copy without it went out, and its
// answer to that, naming no state, would end the wait with no instructions before the state's own
// answer. Only the first: a validator that cannot read the copy without the header either costs one
// more wait, not the run.

class AnswerWait
{
public:
    AnswerWait(
        std::string_view shmName,
        StateHandshake& handshake,
        Timestamp published,
        StateNonce sent) noexcept
        : m_shmName{shmName}
        , m_handshake{handshake}
        , m_published{published}
        , m_sent{sent}
    {}

    // Sends the state, `request` bytes long, and waits for its answer: sendAndAwaitReply with take() as its accept and
    // the handshake's resend interval. `legacy` writes the state again without the header and returns its size, when a
    // state carrying it is answered without it. None when `abandon` stops it.
    [[nodiscard]] std::optional<size_t> await(
        ipc::PosixMessageQueue& req,
        ipc::PosixMessageQueue& res,
        size_t request,
        const std::function<bool()>& abandon,
        const std::function<void(std::string_view)>& onRetry,
        const std::function<size_t()>& legacy,
        std::chrono::nanoseconds slice = std::chrono::milliseconds{200});

    // Reads the answer `bytes` long; true when it ends the wait.
    [[nodiscard]] bool take(size_t bytes);

    // The answer taken; none when the wait ended on one that did not unpack, or did not end.
    [[nodiscard]] auto&& answer(this auto&& self) noexcept { return self.m_answer; }

    // Whether an answer dropped in this wait asked for every account in full.
    [[nodiscard]] bool droppedAskedFullAccounts() const noexcept
    {
        return m_droppedAskedFullAccounts;
    }

private:
    void keepAskForEveryAccount(const msgpack::object& dropped);

    std::string_view m_shmName;
    StateHandshake& m_handshake;
    Timestamp m_published;
    StateNonce m_sent;
    std::optional<ValidatorAnswer> m_answer;
    bool m_droppedAskedFullAccounts{};
    // Whether the state was answered without the header it carried, so goes out again without it, and whether an
    // answer without it naming no state was dropped since.
    bool m_droppedBack{};
    bool m_droppedUnnamed{};
};

// Writes the state `body` again without the handshake header: over the header at the start of the SHM `shm`, mapped
// at `mapped`, then shrinks the SHM to the body. Returns the body's size, which the request queue carries. Nothing
// past the body's end is touched once the SHM is shorter than the mapping.
size_t writeWithoutHeader(
    boost::interprocess::shared_memory_object& shm, char* mapped, std::span<const char> body);

}  // namespace taosim::simulation

//-------------------------------------------------------------------------
