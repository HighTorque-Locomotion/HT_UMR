#pragma once
#include "umr/array.hpp"
#include <string>
namespace umr {
struct LafanMotion {
  std::vector<std::string> names;
  std::vector<int64_t> parents;
  Cache arrays;
  size_t frames = 0;
};
LafanMotion read_lafan_motion(const std::filesystem::path &);
Array lafan_smpl_pose(const LafanMotion &);
void convert_lafan(const std::filesystem::path &, const std::filesystem::path &,
                   const std::filesystem::path &, const std::string &);
} // namespace umr
