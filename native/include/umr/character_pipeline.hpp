#pragma once
#include "umr/config.hpp"
namespace umr {
Value load_character_pipeline_config(const std::filesystem::path &,
                                     const std::filesystem::path &);
Value describe_character_pipeline(Value, const std::filesystem::path &);
void execute_character_pipeline(const Value &, const std::filesystem::path &);
} // namespace umr
