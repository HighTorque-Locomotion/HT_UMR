#pragma once
#include "umr/mesh_binding.hpp"
namespace umr {
std::vector<Float3> source_normal_targets(
    const std::vector<Float3> &vertices, const std::vector<Float3> &reference,
    const std::vector<Face> &faces, const std::vector<int> &face_ids,
    const std::vector<Float3> &robot_normals);
struct SourceSurface {
  std::vector<Float3> points, normals;
};
SourceSurface source_surface(const std::vector<Float3> &vertices,
                             const std::vector<Face> &faces,
                             const MeshBinding &binding);
std::vector<std::array<float, 9>> source_face_rotations(
    const std::vector<Float3> &vertices, const std::vector<Float3> &reference,
    const std::vector<Face> &faces, const std::vector<int> &face_ids);
} // namespace umr
namespace umr {
std::vector<Float3> source_to_retarget_frame(const std::vector<Float3> &,
                                             const std::string &source_type,
                                             const std::string &source_up,
                                             size_t points_per_frame);
struct CenteredSource {
  std::vector<Float3> vertices, joints;
  Float3 center;
};
CenteredSource center_source_template(const std::vector<Float3> &,
                                      const std::vector<Float3> &,
                                      const std::string &mode,
                                      int pelvis_id = 0, int spine_id = 3);
} // namespace umr
