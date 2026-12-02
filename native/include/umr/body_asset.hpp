#pragma once
#include "umr/array.hpp"
#include <optional>
namespace umr {
struct BodyAsset {
  std::filesystem::path model;
  std::optional<Array> template_vertices;
  double pose_scale = 1.;
  std::string variant;
};
BodyAsset resolve_body_asset(const std::filesystem::path &, std::string gender);
} // namespace umr
