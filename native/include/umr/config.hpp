#pragma once
#include "umr/value.hpp"
#include <filesystem>
namespace umr {
Value load_config(const std::filesystem::path &path,
                  const std::filesystem::path &root,
                  bool use_default_extends = true);
Value config_section(const Value &config, const std::string &name);
Value robot_config(const Value &config);
std::filesystem::path resolve_path(const std::string &value,
                                   const Value &config,
                                   const std::filesystem::path &root);
std::vector<std::string> list_of_args(const Value &object);
} // namespace umr
