#pragma once
#include "umr/kdtree.hpp"
namespace umr {
using Float3 = std::array<float, 3>;
using Face = std::array<int, 3>;
struct MeshBinding {
  std::vector<int> face_ids;
  std::vector<Float3> bary, points, normals;
  std::vector<float> errors;
};
std::vector<Vec3>
closest_triangle_points(const std::vector<std::array<Vec3, 3>> &,
                        const std::vector<Vec3> &);
MeshBinding bind_points_to_mesh(const std::vector<Float3> &points,
                                const std::vector<Float3> &vertices,
                                const std::vector<Face> &faces,
                                int nearest_k = 24);
} // namespace umr
