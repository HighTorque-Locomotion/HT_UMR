#pragma once
#include "umr/mesh_binding.hpp"
#include <cstdint>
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
// Matches Trimesh 5.2.2 nearby_faces. An explicit value is available to component
// tests; production callers use the original 16 GiB policy (no environment knob).
struct ProximityOptions {
  uint64_t candidate_memory_limit = uint64_t{16} << 30;
};
SurfaceProjection project_surface(const std::vector<Vec3> &,
                                  const std::vector<Face> &,
                                  const std::vector<Vec3> &,
                                  ProximityOptions = {});
} // namespace umr
