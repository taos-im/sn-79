/*
 * SPDX-FileCopyrightText: 2026 Rayleigh Research <to@rayleigh.re>
 * SPDX-License-Identifier: MIT
 */
#include <taosim/simulation/ValidatorAnswer.hpp>

#include <taosim/simulation/util.hpp>

#include <fmt/format.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <exception>
#include <utility>

//-------------------------------------------------------------------------

namespace taosim::simulation
{

std::optional<ValidatorAnswer> readValidatorAnswer(std::string_view shmName, size_t bytes)
{
    using boost::interprocess::mapped_region;
    using boost::interprocess::open_only;
    using boost::interprocess::read_write;
    using boost::interprocess::shared_memory_object;

    ValidatorAnswer answer;
    answer.shm = shared_memory_object{open_only, shmName.data(), read_write};
    answer.region = mapped_region{answer.shm, read_write};
    const auto* base = std::bit_cast<const char*>(answer.region.get_address());
    // A stale size can outlast the answer it measured; never read past the mapping.
    const auto size = std::min(bytes, answer.region.get_size());
    answer.nonce = readHandshakeHeader({base, size});
    const auto skip = answer.nonce ? kHandshakeHeaderSize : 0uz;
    try {
        answer.oh = msgpack::unpack(base + skip, size - skip);
    } catch (const std::exception& e) {
        fmt::println("Error unpacking validator responses: {}", e.what());
        return std::nullopt;
    }
    return answer;
}

//-------------------------------------------------------------------------

bool asksFullAccounts(const msgpack::object& answer) noexcept
{
    if (answer.type != msgpack::type::MAP) return false;
    for (const auto& [k, val] : answer.via.map) {
        if (k.type != msgpack::type::STR) continue;
        std::string_view key{k.via.str.ptr, k.via.str.size};
        if (key == "fullAccounts") {
            return val.type == msgpack::type::BOOLEAN && val.via.boolean;
        }
    }
    return false;
}

//-------------------------------------------------------------------------

namespace
{

// Whether an answer names the state it answers ("answers"), whichever.
[[nodiscard]] bool namesState(const msgpack::object& answer) noexcept
{
    if (answer.type != msgpack::type::MAP) return false;
    for (const auto& [k, val] : answer.via.map) {
        if (k.type == msgpack::type::STR && std::string_view{k.via.str.ptr, k.via.str.size} == "answers") return true;
    }
    return false;
}

}  // namespace

//-------------------------------------------------------------------------

std::optional<size_t> AnswerWait::await(
    ipc::PosixMessageQueue& req,
    ipc::PosixMessageQueue& res,
    size_t request,
    const std::function<bool()>& abandon,
    const std::function<void(std::string_view)>& onRetry,
    const std::function<size_t()>& legacy,
    std::chrono::nanoseconds slice)
{
    auto accept = [this](size_t bytes) { return take(bytes); };
    const auto reply = ipc::sendAndAwaitReply(
        req, res, request, abandon, onRetry, slice, accept, m_handshake.resendAfter());
    if (!m_droppedBack) return reply;
    if (abandon()) return std::nullopt;
    return ipc::sendAndAwaitReply(
        req, res, legacy(), abandon, onRetry, slice, accept, m_handshake.resendAfter());
}

//-------------------------------------------------------------------------

bool AnswerWait::take(size_t bytes)
{
    m_answer = readValidatorAnswer(m_shmName, bytes);
    if (!m_answer) return true;
    const auto headed = m_handshake.headers();
    const auto& obj = m_answer->oh.get();
    const auto withoutHeader = !m_answer->nonce;
    if (headed && withoutHeader) {
        keepAskForEveryAccount(obj);
        m_handshake.dropBack();
        m_droppedBack = true;
        m_answer.reset();
        fmt::println(
            "The validator answered the state with the handshake header without it; "
            "states go out without it, offering it");
        return true;
    }
    // After the drop-back, the answer to a copy with the header the validator took before it; once.
    const auto lateToTheHeader = m_droppedBack && withoutHeader && !namesState(obj)
        && !std::exchange(m_droppedUnnamed, true);
    const auto answersThisState = !lateToTheHeader && answersState(obj, m_published)
        && m_handshake.accept(m_answer->nonce, m_sent);
    if (!answersThisState) {
        keepAskForEveryAccount(obj);
        const auto why = lateToTheHeader
            ? "naming no state, late to the state with the handshake header"
            : "to another state";
        fmt::println("Dropped a validator answer {}; waiting for the answer to {}", why, m_published);
        m_answer.reset();
        return false;
    }
    if (!headed && m_handshake.headers()) {
        fmt::println(
            "The validator answers with the handshake header: states carry it from the next one");
    }
    return true;
}

//-------------------------------------------------------------------------

void AnswerWait::keepAskForEveryAccount(const msgpack::object& dropped)
{
    if (!asksFullAccounts(dropped)) return;
    m_droppedAskedFullAccounts = true;
    fmt::println("The dropped answer asked for every account in full; kept for the next");
}

//-------------------------------------------------------------------------

size_t writeWithoutHeader(
    boost::interprocess::shared_memory_object& shm, char* mapped, std::span<const char> body)
{
    std::memcpy(mapped, body.data(), body.size());
    shm.truncate(static_cast<boost::interprocess::offset_t>(body.size()));
    return body.size();
}

//-------------------------------------------------------------------------

}  // namespace taosim::simulation

//-------------------------------------------------------------------------
