/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#include <taosim/simulation/StateHandshake.hpp>

#include <algorithm>
#include <bit>
#include <cstring>
#include <random>

//-------------------------------------------------------------------------

namespace taosim::simulation
{

namespace
{

constexpr char kMagic[4] = {'T', 'S', 'N', '1'};

template<typename T>
void putLE(char* out, T value) noexcept
{
    if constexpr (std::endian::native == std::endian::big) value = std::byteswap(value);
    std::memcpy(out, &value, sizeof(T));
}

template<typename T>
[[nodiscard]] T getLE(const char* in) noexcept
{
    T value{};
    std::memcpy(&value, in, sizeof(T));
    if constexpr (std::endian::native == std::endian::big) value = std::byteswap(value);
    return value;
}

}  // namespace

//-------------------------------------------------------------------------

void writeHandshakeHeader(char* out, StateNonce nonce) noexcept
{
    std::memcpy(out, kMagic, sizeof(kMagic));
    putLE<uint32_t>(out + 4, kHandshakeVersion);
    putLE<uint64_t>(out + 8, nonce.epoch);
    putLE<uint64_t>(out + 16, nonce.seq);
}

//-------------------------------------------------------------------------

std::optional<StateNonce> readHandshakeHeader(std::span<const char> bytes) noexcept
{
    if (bytes.size() < kHandshakeHeaderSize || !std::equal(kMagic, kMagic + 4, bytes.data())) return std::nullopt;
    return StateNonce{.epoch = getLE<uint64_t>(bytes.data() + 8), .seq = getLE<uint64_t>(bytes.data() + 16)};
}

//-------------------------------------------------------------------------

uint64_t StateHandshake::drawEpoch()
{
    std::random_device device;
    std::mt19937_64 engine{(static_cast<uint64_t>(device()) << 32) ^ device()};
    uint64_t epoch{};
    while (epoch == 0) epoch = engine();
    return epoch;
}

//-------------------------------------------------------------------------

bool StateHandshake::accept(std::optional<StateNonce> answered, StateNonce sent) noexcept
{
    if (!answered) {
        if (m_headers) return false;
        return true;
    }
    if (m_headers) return *answered == sent;
    // The offer's answer, or a late answer to this state sent with the header before states dropped back.
    if (*answered != StateNonce{} && *answered != sent) return false;
    m_headers = true;
    return true;
}

//-------------------------------------------------------------------------

std::optional<std::chrono::nanoseconds> StateHandshake::resendAfter() const noexcept
{
    if (!m_headers) return std::nullopt;
    return m_resend;
}

}  // namespace taosim::simulation

//-------------------------------------------------------------------------
