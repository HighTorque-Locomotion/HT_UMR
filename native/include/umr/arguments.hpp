#pragma once
#include "umr/config.hpp"
namespace umr {
Value parse_training_arguments(const std::vector<std::string> &);
Value parse_schema_arguments(const std::vector<std::string> &, const Value &);
Value parse_retarget_arguments(const std::vector<std::string> &,
                               const std::filesystem::path &root);
} // namespace umr
