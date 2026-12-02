#pragma once
#include "umr/mesh_binding.hpp"
#include "umr/value.hpp"
namespace umr {
struct LocalMesh {
  std::vector<Float3> vertices;
  std::vector<Face> faces;
};
struct CenterFrame {
  Vec3 position;
  std::array<double, 9> rotation;
  std::string label;
};
struct RootMesh {
  LocalMesh mesh;
  std::vector<int> face_geoms;
  CenterFrame center;
};
LocalMesh geom_local_mesh(const mjModel *, int geom);
std::vector<int> surface_geoms(const mjModel *, const std::string &policy);
CenterFrame point_cloud_center(const mjModel *, const mjData *, const Value &);
RootMesh collect_root_mesh(const mjModel *, const mjData *,
                           const std::vector<int> &geoms, const Value &center);
RootMesh collect_root_mesh_frame(const mjModel *, const mjData *,
                                 const std::vector<int> &, const CenterFrame &);
SlotTemplate bind_robot_mesh(const mjModel *, const mjData *, const RootMesh &,
                             const std::vector<Float3> &points_smpl,
                             const std::array<float, 9> &transform,
                             int nearest_k, bool project);
} // namespace umr
