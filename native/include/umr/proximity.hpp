#pragma once
#include "umr/mesh_binding.hpp"
namespace umr {
struct ClippedMesh {
  std::vector<Vec3> vertices;
  std::vector<Face> faces;
  std::vector<int64_t> geoms;
};
ClippedMesh clip_region_mesh(const std::vector<Vec3> &,
                             const std::vector<Face> &, int, const Vec3 &,
                             const Vec3 &);
struct SurfaceProjection {
  std::vector<Vec3> points, normals;
  std::vector<double> distances;
  std::vector<int64_t> faces, candidate_ids, candidate_counts;
};
SurfaceProjection project_surface(const std::vector<Vec3> &,
                                  const std::vector<Face> &,
                                  const std::vector<Vec3> &);
} // namespace umr
