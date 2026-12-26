#include "stratum.h"

#include <stdexcept>

#include "../../third_party/nlohmann/json.hpp"

using nlohmann::json;

namespace net {

std::string check_login(const std::string& login) {
    if (login.empty()) return "no Pearl address or Kryptex account given";
    for (char c : login)
        if (c <= 0x20 || c >= 0x7f || c == '/' || c == '"' || c == '\\')
            return "the address or account contains a space or a character that is not allowed";
    if (login.rfind("prl1", 0) == 0) return login.size() >= 40 ? "" : "this Pearl address is too short";
    // Anything else is taken as a pool account: an e-mail address or a user name.
    if (login.size() < 3 || login.size() > 100) return "this account name has an unexpected length";
    return "";
}

std::string mask_login(const std::string& login) {
    if (login.size() <= 8) return std::string(login.size(), '*');
    return login.substr(0, 4) + "..." + login.substr(login.size() - 4);
}

std::string authorize_line(long long id, const std::string& wallet, const std::string& worker, const std::string& agent,
                           const std::string& password, const std::string& device) {
    json p = {{"wallet", wallet + "/" + worker}, {"agent", agent}, {"password", password}, {"type", "v2"},
              {"devices", json::array({device})}};
    return json{{"id", id}, {"method", "mining.authorize"}, {"params", p}}.dump() + "\n";
}

std::string submit_line(long long id, const std::string& job_id, const std::string& proof_b64) {
    return json{{"id", id}, {"method", "mining.submit"}, {"params", {{"job_id", job_id}, {"plain_proof", proof_b64}}}}.dump() +
           "\n";
}

Message parse_line(const std::string& line) {
    json j = json::parse(line, nullptr, false);
    if (j.is_discarded() || !j.is_object()) throw std::runtime_error("invalid JSON line");
    Message m;
    if (j.value("method", "") == "mining.notify") {
        const json& p = j.at("params");
        if (!p.is_object()) throw std::runtime_error("mining.notify: params is not an object");
        auto header = pearl::from_hex(p.at("header").get<std::string>());
        auto target = pearl::from_hex(p.at("target").get<std::string>());
        if (header.size() != pearl::HEADER_LEN) throw std::runtime_error("mining.notify: header of unexpected size");
        if (target.size() != 32) throw std::runtime_error("mining.notify: target of unexpected size");
        m.kind = Message::Notify;
        std::copy(header.begin(), header.end(), m.job.header.begin());
        uint8_t le[32];  // the target arrives big-endian
        for (int i = 0; i < 32; i++) le[i] = target[31 - i];
        m.job.target = pearl::U256::from_le(le);
        const json& id = p.at("job_id");
        m.job.job_id = id.is_string() ? id.get<std::string>() : id.dump();
        m.job.cert_version = p.value("cert_version", 0);
        m.job.height = p.value("height", (uint64_t)0);
        return m;
    }
    if (j.contains("result") && j.contains("id") && j["id"].is_number_integer()) {
        m.kind = Message::Result;
        m.id = j["id"].get<long long>();
        m.ok = j["result"].is_boolean() && j["result"].get<bool>();
        if (j.contains("error") && !j["error"].is_null()) m.error = j["error"].dump();
        if (j.contains("type") && j["type"].is_string()) m.type = j["type"].get<std::string>();
        return m;
    }
    return m;
}

}  // namespace net
