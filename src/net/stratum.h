// Messages of the Pearl pool protocol, "object" dialect (Kryptex
// specification: github.com/kryptex/spec, PEARL.md). Newline-delimited
// JSON; the miner speaks first; the share is the plain proof.
#pragma once
#include <cstdint>
#include <string>

#include "../core/pearl.h"

namespace net {

struct Job {
    std::string job_id;
    pearl::HeaderBytes header{};
    pearl::U256 target;      // share target, 256 bits
    int cert_version = 0;
    uint64_t height = 0;
};

struct Message {
    enum Kind { Notify, Result, Other } kind = Other;
    Job job;             // Notify
    long long id = -1;   // Result
    bool ok = false;     // Result: accepted
    std::string error;   // Result: text of the error, if any
    std::string type;    // Result of the authentication: "v2" if the pool accepts gzip
};

// What the pool pays to: a public Pearl address (prl1...), or a Kryptex account
// (its e-mail address or user name) for payouts converted by the pool.
// Returns an empty string if `login` is usable, otherwise why it is not.
std::string check_login(const std::string& login);
// The same login with its middle hidden, for logs.
std::string mask_login(const std::string& login);

std::string authorize_line(long long id, const std::string& wallet, const std::string& worker, const std::string& agent,
                           const std::string& password, const std::string& device);
std::string submit_line(long long id, const std::string& job_id, const std::string& proof_b64);

// Throws std::runtime_error if the line is not JSON or if a job is malformed.
Message parse_line(const std::string& line);

}  // namespace net
