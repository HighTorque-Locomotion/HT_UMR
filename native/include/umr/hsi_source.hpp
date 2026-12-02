#pragma once
#include "umr/array.hpp"
#include "umr/value.hpp"
namespace umr {
bool is_grail_sequence(const std::filesystem::path &);
std::string hsi_dataset_kind(const std::filesystem::path &);
Value resolve_hiphi_objects(const std::filesystem::path &);
Value discover_hsi_objects(const std::filesystem::path &);
Cache hsi_standard_motion(const std::string &, const std::filesystem::path &,
                          const std::filesystem::path &object_dir = {});
} // namespace umr
