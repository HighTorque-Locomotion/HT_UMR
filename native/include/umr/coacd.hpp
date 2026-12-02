#pragma once
#include <array>
#include <cstdint>
#include <vector>
namespace umr {
struct ConvexMesh {
  std::vector<std::array<double, 3>> vertices;
  std::vector<std::array<int32_t, 3>> faces;
};
struct CoacdOptions {
  double threshold = .05;
  int max_convex_hull = -1, preprocess_mode = 0, preprocess_resolution = 50,
      resolution = 2000, mcts_nodes = 20, mcts_iterations = 100,
      mcts_max_depth = 3;
  bool pca = false, merge = true, decimate = false;
  int max_ch_vertex = 256;
  bool extrude = false;
  double extrude_margin = .01;
  int apx_mode = 0;
  unsigned seed = 0;
};
std::vector<ConvexMesh> decompose_coacd(const ConvexMesh &,
                                        const CoacdOptions &);
} // namespace umr
