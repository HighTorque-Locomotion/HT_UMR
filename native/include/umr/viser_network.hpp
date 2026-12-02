#pragma once
#include "umr/value.hpp"
namespace umr {
Value viser_network_rows(std::string host, int port,
                         const Value &forwarded = {});
}
