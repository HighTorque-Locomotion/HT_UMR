#pragma once
#include "umr/array.hpp"
#include "umr/frame.hpp"
namespace umr {
std::array<double, 4> matrix_quaternion_wxyz(const double *rotation);
std::array<double, 4> source_heading(const std::array<float, 3> &left,
                                     const std::array<float, 3> &right,
                                     bool soma);
std::vector<Vec3> transport_cached_normals(
    const float *rotations, const std::vector<std::array<float, 3>> &reference,
    const std::vector<int> &selected, const std::vector<Vec3> &source);
} // namespace umr
namespace umr {
class CachedFrameReader {
  std::map<std::string, Array> arrays_;
  FrameInput prototype_;
  std::vector<std::array<float, 3>> reference_;
  std::vector<double> initial_;
  bool normals_offset_, self_contact_, soma_;
  int root_, left_, right_;

public:
  CachedFrameReader(Cache arrays, FrameInput prototype,
                    std::vector<std::array<float, 3>> reference,
                    std::vector<double> initial, bool normal_offset,
                    bool self_contact, int root = 0, int left = 1,
                    int right = 2, bool soma = false);
  size_t frames() const;
  FrameInput operator()(size_t frame) const;
};
} // namespace umr
