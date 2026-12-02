#pragma once
#include <filesystem>

#include "umr/mesh_binding.hpp"
#include "umr/value.hpp"
namespace umr {
struct Segment {
  std::string name;
  int id, samples;
  double point_cost, normal_cost;
};
struct ArmSplit {
  std::string source, target;
  double start = 0, end = .3;
};
class BodySegments {
  std::vector<Segment> segments_;
  std::vector<ArmSplit> splits_{{"leftArm", "leftUpperArm"},
                                {"rightArm", "rightUpperArm"}};

public:
  BodySegments();
  void configure(const Value &config);
  const std::vector<Segment> &segments() const { return segments_; }
  std::vector<int> label_slots(const std::vector<int> &face_parts,
                               const MeshBinding &) const;
  std::vector<int> label_soma_nearest(const std::vector<Float3> &,
                                      const std::vector<Float3> &,
                                      const std::vector<std::string> &) const;
  std::vector<int> sample(const std::vector<int> &parts, uint64_t seed) const;
  std::vector<double> costs(const std::vector<int> &parts, bool normal) const;
};
std::vector<int>
load_smplx_face_parts(const std::filesystem::path &segmentation,
                      const std::filesystem::path &mapping = {});
} // namespace umr
