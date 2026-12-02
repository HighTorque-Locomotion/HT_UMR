#pragma once
#include "umr/coacd.hpp"
#include <filesystem>
namespace umr {
struct AttributedMesh {
  ConvexMesh mesh;
  std::vector<std::array<double, 2>> uv;
  std::vector<std::array<double, 3>> normals;
};
AttributedMesh read_collision_obj(const std::filesystem::path &,
                                  bool process = true);
void process_collision_mesh(AttributedMesh &);
} // namespace umr
