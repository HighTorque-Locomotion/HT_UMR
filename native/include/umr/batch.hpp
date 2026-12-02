#pragma once
#include "umr/config.hpp"
namespace umr {
Value parse_batch_arguments(const std::vector<std::string> &,
                            const std::filesystem::path &);
Value describe_batch(const Value &, const std::filesystem::path &);
Value boneseed_template_configs(const Value &, const std::filesystem::path &,
                                const Value &, const std::filesystem::path &);
std::vector<std::filesystem::path>
discover_batch_motions(const std::filesystem::path &,
                       const std::vector<std::string> &, bool, bool);
std::string batch_motion_stem(const std::filesystem::path &,
                              const std::filesystem::path &);
Value batch_template_config(const Value &, const std::filesystem::path &,
                            const Value &, const std::filesystem::path &);
} // namespace umr
namespace umr {
int run_batch(Value, const std::filesystem::path &);
}
