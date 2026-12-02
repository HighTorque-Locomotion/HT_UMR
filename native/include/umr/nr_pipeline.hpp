#pragma once
#include "umr/config.hpp"
namespace umr {
Value parse_nr_pipeline_arguments(const std::vector<std::string> &,
                                  const std::filesystem::path &);
Value nr_runtime_config(const Value &, const Value &,
                        const std::filesystem::path &,
                        const std::filesystem::path &);
void execute_nr_pipeline(const Value &, const std::filesystem::path &);
} // namespace umr
