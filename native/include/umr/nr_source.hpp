#pragma once
#include "umr/array.hpp"
#include "umr/mesh_binding.hpp"
#include "umr/value.hpp"
#include <array>
namespace umr {
struct NrBvhNode {
  std::string name;
  int parent = -1;
  std::array<double, 3> offset{};
  std::vector<std::string> channels;
  size_t channel_start = 0;
};
struct NrBvh {
  std::vector<NrBvhNode> nodes;
  std::vector<double> values;
  size_t frames = 0, width = 0;
  double frame_time = 0;
};
NrBvh read_nr_bvh(const std::filesystem::path &);
Cache nr_bvh_tracks(const NrBvh &, const std::vector<int32_t> &);
std::vector<double> nr_bone_world_matrices(const Cache &, const NrBvh &,
                                           const std::vector<int32_t> &);
std::vector<Float3> nr_skin_vertices(const Cache &, const std::vector<double> &,
                                     size_t frames,
                                     const std::vector<int32_t> &);
struct NrSurface {
  std::vector<Float3> points, normals, joints;
};
NrSurface nr_skin_surface(const Cache &, const NrBvh &,
                          const std::vector<int32_t> &,
                          const std::vector<Face> &, const MeshBinding &,
                          size_t chunk_size = 256);
std::vector<Float3>
nr_transport_vectors(const Cache &, const NrBvh &, const std::vector<int32_t> &,
                     const std::vector<Float3> &, const std::vector<Face> &,
                     const MeshBinding &, const std::vector<Float3> &,
                     size_t chunk_size = 256);
} // namespace umr
