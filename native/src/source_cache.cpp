#include "umr/source_cache.hpp"
#include "umr/numerics.hpp"
#include <algorithm>
#include <cmath>
extern "C" float cblas_sdot64_(int64_t, const float *, int64_t, const float *,
                               int64_t);
namespace umr {
namespace {
Vec3 cross(const Vec3 &a, const Vec3 &b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
// SciPy 1.17.1 _from_matrix_orthogonal operation order; BSD license in
// reference/.
} // namespace
std::array<double, 4> matrix_quaternion_wxyz(const double *r) {
  double decision[4] = {r[0], r[4], r[8], (r[0] + r[4]) + r[8]};
  int choice = 0;
  for (int i = 1; i < 4; ++i)
    if (decision[i] > decision[choice])
      choice = i;
  double q[4];
  if (choice != 3) {
    int i = choice, j = (i + 1) % 3, k = (j + 1) % 3;
    q[i] = (1. - decision[3]) + 2. * r[i * 3 + i];
    q[j] = r[j * 3 + i] + r[i * 3 + j];
    q[k] = r[k * 3 + i] + r[i * 3 + k];
    q[3] = r[k * 3 + j] - r[j * 3 + k];
  } else {
    q[0] = r[7] - r[5];
    q[1] = r[2] - r[6];
    q[2] = r[3] - r[1];
    q[3] = 1. + decision[3];
  }
  double norm =
      std::sqrt(((q[0] * q[0] + q[1] * q[1]) + q[2] * q[2]) + q[3] * q[3]);
  for (auto &v : q)
    v /= norm;
  return {q[3], q[0], q[1], q[2]};
}
std::array<double, 4> source_heading(const std::array<float, 3> &l,
                                     const std::array<float, 3> &r, bool soma) {
  Vec3 left;
  float delta[3] = {l[0] - r[0], l[1] - r[1], 0.f};
  if (soma) {
    for (int k = 0; k < 3; ++k)
      left[k] = delta[k];
    if (norm3(left.data()) < 1e-6)
      left = {0., 1., 0.};
    double norm = norm3(left.data());
    for (auto &x : left)
      x /= norm;
  } else {
    float norm = std::sqrt(0.f + cblas_sdot64_(3, delta, 1, delta, 1));
    if (norm < 1e-6) {
      left = {0., 1., 0.};
    } else
      for (int k = 0; k < 3; ++k)
        left[k] = static_cast<float>(delta[k] / norm);
  }
  Vec3 up = {0., 0., 1.};
  auto forward = cross(left, up);
  if (norm3(forward.data()) < 1e-6)
    forward = {1., 0., 0.};
  double norm = norm3(forward.data());
  for (auto &x : forward)
    x /= norm;
  left = cross(up, forward);
  double matrix[9];
  for (int k = 0; k < 3; ++k) {
    matrix[k * 3] = forward[k];
    matrix[k * 3 + 1] = left[k];
    matrix[k * 3 + 2] = up[k];
  }
  return matrix_quaternion_wxyz(matrix);
}
std::vector<Vec3> transport_cached_normals(
    const float *rotations, const std::vector<std::array<float, 3>> &reference,
    const std::vector<int> &selected, const std::vector<Vec3> &source) {
  auto result = source;
  for (size_t i = 0; i < selected.size(); ++i) {
    int id = selected[i];
    Vec3 normal;
    for (int k = 0; k < 3; ++k)
      normal[k] = reference.at(id)[k];
    double length = std::max(row_norm3(normal.data()), 1e-12);
    for (auto &v : normal)
      v /= length;
    Vec3 rotated;
    for (int row = 0; row < 3; ++row) {
      double value = 0.;
      for (int k = 0; k < 3; ++k)
        value +=
            static_cast<double>(rotations[i * 9 + row * 3 + k]) * normal[k];
      rotated[row] = value;
    }
    length = std::max(row_norm3(rotated.data()), 1e-12);
    for (int k = 0; k < 3; ++k)
      result.at(id)[k] = static_cast<float>(rotated[k] / length);
  }
  return result;
}
} // namespace umr
namespace umr {
CachedFrameReader::CachedFrameReader(
    Cache arrays, FrameInput prototype,
    std::vector<std::array<float, 3>> reference, std::vector<double> initial,
    bool normal_offset, bool self_contact, int root, int left, int right,
    bool soma)
    : prototype_(std::move(prototype)), reference_(std::move(reference)),
      initial_(std::move(initial)), normals_offset_(normal_offset),
      self_contact_(self_contact), soma_(soma), root_(root), left_(left),
      right_(right) {
  for (auto &[key, array] : arrays)
    arrays_.emplace(key, std::move(array));
}
size_t CachedFrameReader::frames() const {
  return arrays_.at("source_slots").shape.at(0);
}
FrameInput CachedFrameReader::operator()(size_t frame) const {
  if (frame >= frames())
    throw std::out_of_range("source frame index");
  auto input = prototype_;
  auto floats = [&](const char *key) -> const float * {
    auto &a = arrays_.at(key);
    if (a.dtype != "<f4" || a.fortran)
      throw std::invalid_argument(
          std::string("cached source requires C float32: ") + key);
    return reinterpret_cast<const float *>(a.data + frame * a.strides.at(0));
  };
  auto vectors = [&](const char *key) {
    auto &a = arrays_.at(key);
    size_t count = a.shape.at(1);
    auto *p = floats(key);
    std::vector<Vec3> v(count);
    for (size_t i = 0; i < count; ++i)
      for (int k = 0; k < 3; ++k)
        v[i][k] = p[i * 3 + k];
    return v;
  };
  input.source = vectors("source_slots");
  input.normals = vectors("source_slot_normals");
  input.normal_targets.reset();
  if (normals_offset_ && arrays_.contains("normal_targets"))
    input.normal_targets = vectors("normal_targets");
  else if (normals_offset_)
    input.normal_targets =
        transport_cached_normals(floats("source_face_rotations"), reference_,
                                 input.selected, *input.normals);
  auto &ground = arrays_.at("ground");
  if (ground.nbytes) {
    auto *g = floats("ground");
    auto *w = floats("ground_weights");
    input.ground_distances = std::vector<double>(g, g + ground.shape.at(1));
    input.ground_weights = std::vector<double>(w, w + ground.shape.at(1));
  } else {
    input.ground_distances.reset();
    input.ground_weights.reset();
  }
  input.self_contact.reset();
  if (self_contact_) {
    auto &counts = arrays_.at("self_contact_counts");
    if (counts.dtype != "<i4")
      throw std::invalid_argument("source contact counts dtype");
    int count = reinterpret_cast<const int *>(counts.data)[frame];
    auto &pairs = arrays_.at("self_contact_pair_ids");
    if (count < 0 || static_cast<size_t>(count) > pairs.shape.at(1))
      throw std::invalid_argument("source contact count range");
    auto *p =
        reinterpret_cast<const int *>(pairs.data + frame * pairs.strides.at(0));
    SelfContact contact;
    for (int i = 0; i < count; ++i)
      contact.pairs.push_back({p[i * 2], p[i * 2 + 1]});
    auto *dist = floats("self_contact_distances");
    auto *weights = floats("self_contact_weights");
    contact.distances.assign(dist, dist + count);
    contact.weights.assign(weights, weights + count);
    input.self_contact = std::move(contact);
  }
  input.qpos = initial_;
  input.previous.reset();
  input.previous2.reset();
  auto *joints = floats("joints_scaled");
  for (int k = 0; k < 3; ++k)
    input.qpos.at(k) = joints[root_ * 3 + k];
  std::array<float, 3> left, right;
  for (int k = 0; k < 3; ++k) {
    left[k] = joints[left_ * 3 + k];
    right[k] = joints[right_ * 3 + k];
  }
  auto heading = source_heading(left, right, soma_);
  std::copy(heading.begin(), heading.end(), input.qpos.begin() + 3);
  return input;
}
} // namespace umr
