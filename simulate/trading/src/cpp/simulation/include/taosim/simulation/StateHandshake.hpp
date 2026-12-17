/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <chrono>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

//-------------------------------------------------------------------------

namespace taosim::simulation
{

// THE STATE AND ITS ANSWER CARRY A NONCE: (epoch, seq), the epoch drawn at each engine start and the
// seq counting the states it publishes. It rides in a 24-byte little-endian header ahead of the msgpack in /state, and
// the validator echoes it ahead of its answer in /responses: b'TSN1', u32 version, u64 epoch, u64 seq. The queues still
// carry sizes, the header counted in them. A state or answer without the header opens as a msgpack map.
struct StateNonce
{
    uint64_t epoch{};
    uint64_t seq{};

    bool operator==(const StateNonce&) const = default;
};

inline constexpr size_t kHandshakeHeaderSize = 24;
inline constexpr uint32_t kHandshakeVersion = 1;
// How long an unanswered state waits before it is sent again, once the validator reads the header and so answers a
// state sent again from the answer it already wrote.
inline constexpr std::chrono::seconds kHandshakeResend{15};

void writeHandshakeHeader(char* out, StateNonce nonce) noexcept;
[[nodiscard]] std::optional<StateNonce> readHandshakeHeader(std::span<const char> bytes) noexcept;

// The engine's side. Its states go out without the header, each offering it with the top-level key 'tsn': 1, until a
// validator answers with the header (at the zero nonce, answering an offer); from then on they carry it. A validator
// that answers without the header keeps them legacy, so either side may be deployed first.
//
// A STATE CARRYING THE HEADER ANSWERED WITHOUT IT DROPS STATES BACK TO LEGACY, still offering it (dropBack).
// Every answer of a validator that reads the header carries it, so only a validator rolled back to a release
// before the header answers so, and it cannot read a state carrying it. A validator that reads the header answers the
// offer with it and switches them back.
class StateHandshake
{
public:
    // `resend`: how long a state carrying the header waits unanswered before it is sent again.
    explicit StateHandshake(
        uint64_t epoch = drawEpoch(), std::chrono::nanoseconds resend = kHandshakeResend) noexcept
        : m_epoch{epoch}
        , m_resend{resend}
    {}

    [[nodiscard]] static uint64_t drawEpoch();

    // The nonce of the state about to be published.
    [[nodiscard]] StateNonce next() noexcept { return {m_epoch, ++m_seq}; }

    [[nodiscard]] bool headers() const noexcept { return m_headers; }

    // Whether an answer carrying `answered` (none: no header) answers the state `sent`. Once states carry the header
    // only the answer naming `sent` does; before, an answer at the zero nonce answers the offer and switches states to
    // the header, as does one naming `sent`, which went out with the header before they dropped back; one without the
    // header keeps them legacy. A caller still checks the state an answer names.
    [[nodiscard]] bool accept(std::optional<StateNonce> answered, StateNonce sent) noexcept;

    // States go out without the header again, offering it, after one carrying it was answered without it.
    void dropBack() noexcept { m_headers = false; }

    // How long to wait before sending an unanswered state again: the resend interval once states carry the header, the
    // queue's full timeout (none) before, since a validator without it would answer a state sent again as a new one.
    [[nodiscard]] std::optional<std::chrono::nanoseconds> resendAfter() const noexcept;

private:
    uint64_t m_epoch{};
    uint64_t m_seq{};
    std::chrono::nanoseconds m_resend;
    bool m_headers{};
};

}  // namespace taosim::simulation

//-------------------------------------------------------------------------
