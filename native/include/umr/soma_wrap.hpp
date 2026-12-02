#pragma once
#include <filesystem>
#include "umr/robot_mesh.hpp"
namespace umr {
LocalMesh read_segment_obj(const std::filesystem::path &);
std::filesystem::path soma_wrap_assets(const std::filesystem::path &root);
struct SomaWrapLabels {
  std::vector<int> vertices;
  std::vector<float> errors;
};
SomaWrapLabels soma_wrap_labels(const std::filesystem::path &assets,
                                const std::vector<int> &base_face_parts);
std::vector<int> majority_face_labels(const std::vector<Face> &,
                                      const std::vector<int> &);
} // namespace umr
