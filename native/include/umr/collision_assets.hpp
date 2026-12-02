#pragma once
#include "umr/coacd.hpp"
#include "umr/value.hpp"
#include <filesystem>
namespace umr {
std::pair<std::vector<std::filesystem::path>, std::string>
build_collision_assets(const std::filesystem::path &,
                       const std::filesystem::path &, const CoacdOptions &);
void prepare_hiphi_object(const Value &, double mesh_scale = .01,
                          bool overwrite = false, bool validate = true,
                          const CoacdOptions *custom_options = nullptr);
} // namespace umr
