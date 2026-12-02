#pragma once
#include "umr/config.hpp"
namespace umr {
std::pair<std::filesystem::path, std::filesystem::path>
prepare_adapt_inputs(const Value &, const std::filesystem::path &,
                     bool force = false, bool dry_run = false);
void run_adapt_prepare(const std::vector<std::string> &,
                       const std::filesystem::path &);
} // namespace umr
