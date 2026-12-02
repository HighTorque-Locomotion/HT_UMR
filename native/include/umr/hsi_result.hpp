#pragma once
#include "umr/config.hpp"
namespace umr {
void patch_hsi_result(const std::filesystem::path &, const Value &,
                      const std::string &, const std::filesystem::path &,
                      const std::filesystem::path &objects = {});
bool hsi_result_compatible(const std::filesystem::path &, const Value &,
                           const std::filesystem::path &motion,
                           const std::string &,
                           const std::filesystem::path &source);
} // namespace umr
