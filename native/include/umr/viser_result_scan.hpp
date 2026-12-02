#pragma once
#include "umr/value.hpp"
#include <filesystem>
namespace umr {
std::filesystem::path resolve_viser_result_directory(const std::string &);
std::string viser_recording_prefix(const std::string &);
std::vector<std::filesystem::path>
scan_viser_result_files(const std::filesystem::path &);
Value viser_result_labels(const std::filesystem::path &,
                          const std::vector<std::filesystem::path> &);
} // namespace umr
