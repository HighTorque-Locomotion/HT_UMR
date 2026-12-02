#pragma once
#include "umr/config.hpp"
namespace umr {
Value parse_hsi_arguments(const std::vector<std::string> &,
                          const std::filesystem::path &, bool hiphi = false);
void execute_hsi_pipeline(const Value &, const std::filesystem::path &);
} // namespace umr
