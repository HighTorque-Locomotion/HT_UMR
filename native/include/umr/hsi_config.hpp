#pragma once
#include "umr/config.hpp"
namespace umr {
std::string hsi_safe_name(const std::string &);
Value load_hsi_config(const std::filesystem::path &,
                      const std::filesystem::path &,
                      const std::filesystem::path &root);
std::pair<std::string, std::filesystem::path>
resolve_hsi_sequence(const Value &, const Value &options,
                     const std::filesystem::path &root);
Value hsi_runtime_config(const Value &, const std::string &,
                         const std::filesystem::path &,
                         const std::filesystem::path &motion_npz,
                         const std::filesystem::path &work,
                         const Value &options,
                         const std::filesystem::path &root,
                         const std::filesystem::path &objects = {});
} // namespace umr
