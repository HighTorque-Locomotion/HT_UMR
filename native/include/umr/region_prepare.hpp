#pragma once
#include "umr/value.hpp"
#include <filesystem>
namespace umr {
Value parse_region_prepare_arguments(const std::vector<std::string> &,
                                     const std::filesystem::path &);
Value parse_region_capture_arguments(const std::vector<std::string> &);
void capture_regions(Value, const std::filesystem::path &,
                     const std::filesystem::path &);
void prepare_regions(const Value &);
} // namespace umr
