#pragma once
#include "umr/arguments.hpp"
namespace umr {
Value parse_view_arguments(const std::vector<std::string> &,
                           const std::filesystem::path &root);
void run_view_workflow(const Value &, const std::filesystem::path &root);
} // namespace umr
namespace umr {
void run_all_view_workflow(const Value &, const std::filesystem::path &root);
}
