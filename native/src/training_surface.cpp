#include "umr/training_surface.hpp"
#include "umr/random.hpp"
#include "umr/training_exterior.hpp"
#include "umr/value.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
namespace umr {
namespace {
using V = std::array<double, 3>;
double sum(const double *a, size_t n) {
  if (n < 8) {
    double s = -0.;
    for (size_t i = 0; i < n; ++i)
      s += a[i];
    return s;
  }
  if (n <= 128) {
    double r[8];
    std::copy_n(a, 8, r);
    size_t i = 8;
    for (; i < n - 7; i += 8)
      for (int j = 0; j < 8; ++j)
        r[j] += a[i + j];
    double s =
        ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i)
      s += a[i];
    return s;
  }
  size_t half = n / 2;
  half -= half % 8;
  return sum(a, half) + sum(a + half, n - half);
}
V sub(const V &a, const V &b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
double norm(const V &a) {
  return std::sqrt((a[0] * a[0] + a[1] * a[1]) + a[2] * a[2]);
}
double uniform(Pcg64 &r) { return double(r.next64() >> 11) * 0x1.0p-53; }
} // namespace
std::pair<at::Tensor, at::Tensor>
sample_training_surface(at::Tensor vertices, at::Tensor faces,
                        const SurfaceSamplingOptions &o) {
  vertices = vertices.to(at::kCPU).to(at::kDouble).contiguous();
  faces = faces.to(at::kCPU).to(at::kInt).contiguous();
  auto *vp = vertices.data_ptr<double>();
  auto *fp = faces.data_ptr<int>();
  std::vector<std::array<V, 3>> triangles;
  std::vector<std::array<int, 3>> valid_faces;
  std::vector<V> normals;
  std::vector<double> areas;
  std::vector<int> valid_ids;
  for (int64_t i = 0; i < faces.size(0); ++i) {
    std::array<V, 3> triangle;
    std::array<int, 3> ids;
    for (int j = 0; j < 3; ++j) {
      int id = fp[i * 3 + j];
      if (id < 0)
        id += vertices.size(0);
      if (id < 0 || id >= vertices.size(0))
        throw Error("IndexError", "Mesh index out of bounds");
      ids[j] = fp[i * 3 + j];
      std::copy_n(vp + id * 3, 3, triangle[j].begin());
    }
    auto a = sub(triangle[1], triangle[0]), b = sub(triangle[2], triangle[0]);
    V cross = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
               a[0] * b[1] - a[1] * b[0]};
    double length = norm(cross), area = .5 * length;
    if (!(area > 1e-12))
      continue;
    for (auto &v : cross)
      v /= length;
    triangles.push_back(triangle);
    valid_faces.push_back(ids);
    normals.push_back(cross);
    areas.push_back(area);
    valid_ids.push_back(i);
  }
  if (areas.empty())
    throw Error("ValueError",
                "No valid mesh triangles found for surface sampling.");
  if (o.curvature_weight > 0.) {
    std::vector<double> scores(areas.size());
    std::vector<int> counts(areas.size());
    std::map<std::pair<int, int>, size_t> adjacent;
    for (size_t i = 0; i < areas.size(); ++i)
      for (int j = 0; j < 3; ++j) {
        int a = valid_faces[i][j], b = valid_faces[i][(j + 1) % 3];
        auto edge = std::minmax(a, b);
        auto [it, inserted] = adjacent.emplace(edge, i);
        if (inserted)
          continue;
        size_t other = it->second;
        auto x = normals[i], y = normals[other];
        double dot = (x[0] * y[0] + x[1] * y[1]) + x[2] * y[2];
        double delta = 1. - std::clamp(dot, -1., 1.);
        scores[i] += delta;
        scores[other] += delta;
        ++counts[i];
        ++counts[other];
      }
    std::vector<double> positive;
    for (size_t i = 0; i < scores.size(); ++i) {
      scores[i] /= std::max(counts[i], 1);
      if (scores[i] > 0.)
        positive.push_back(scores[i]);
    }
    double scale = 0.;
    if (!positive.empty()) {
      std::sort(positive.begin(), positive.end());
      double rank = (positive.size() - 1) * .95;
      size_t lo = std::floor(rank), hi = std::ceil(rank);
      double t = rank - lo;
      double delta = positive[hi] - positive[lo];
      scale =
          t >= .5 ? positive[hi] - delta * (1. - t) : positive[lo] + delta * t;
    }
    for (size_t i = 0; i < areas.size(); ++i) {
      double c = scores[i];
      if (scale > 1e-12)
        c = std::clamp(c / scale, 0., 1.);
      areas[i] *= 1. + o.curvature_weight *
                           std::pow(c, std::max(o.curvature_power, 1e-6));
    }
  }
  int64_t multiplier =
      o.exterior ? (o.exterior_method == "first_hit" ? 12 : 4) : 1;
  int64_t count = std::max(o.points * o.oversample * multiplier, o.points);
  if (count < 0)
    throw Error("ValueError", "negative dimensions are not allowed");
  double total = sum(areas.data(), areas.size()), running = 0.;
  std::vector<double> cdf;
  for (auto a : areas) {
    running += a / total;
    cdf.push_back(running);
  }
  for (auto &a : cdf)
    a /= running;
  Pcg64 rng(o.seed);
  std::vector<size_t> picked(count);
  for (auto &i : picked)
    i = std::upper_bound(cdf.begin(), cdf.end(), uniform(rng)) - cdf.begin();
  std::vector<double> r1(count), r2(count);
  for (auto &r : r1)
    r = std::sqrt(uniform(rng));
  for (auto &r : r2)
    r = uniform(rng);
  std::vector<V> points(count);
  std::vector<int> ids(count);
  for (int64_t i = 0; i < count; ++i) {
    auto &t = triangles[picked[i]];
    double w0 = 1. - r1[i], w1 = r1[i] * (1. - r2[i]), w2 = r1[i] * r2[i];
    for (int j = 0; j < 3; ++j)
      points[i][j] = (w0 * t[0][j] + w1 * t[1][j]) + w2 * t[2][j];
    ids[i] = valid_ids[picked[i]];
  }
  if (o.exterior) {
    std::vector<V> candidate_normals(count);
    for (int64_t i = 0; i < count; ++i)
      candidate_normals[i] = normals[picked[i]];
    auto mask = training_exterior_mask(vertices, faces, points,
                                       candidate_normals, ids, o);
    std::vector<V> kept;
    std::vector<int> kept_ids;
    for (int64_t i = 0; i < count; ++i)
      if (mask[i]) {
        kept.push_back(points[i]);
        kept_ids.push_back(ids[i]);
      }
    if (int64_t(kept.size()) < o.points)
      throw Error("RuntimeError",
                  "Exterior filter kept fewer candidates than requested. "
                  "Refusing to fall back to internal surfaces.");
    points = std::move(kept);
    ids = std::move(kept_ids);
    count = points.size();
  }
  std::vector<int64_t> selected;
  if (count <= o.points) {
    selected.resize(count);
    std::iota(selected.begin(), selected.end(), 0);
  } else {
    Pcg64 fps(o.seed);
    selected.push_back(fps.bounded(count - 1));
    std::vector<double> nearest(count, INFINITY);
    for (int64_t step = 1; step < o.points; ++step) {
      auto center = points[selected.back()];
      for (int64_t i = 0; i < count; ++i) {
        auto d = sub(points[i], center);
        double dist = (d[0] * d[0] + d[1] * d[1]) + d[2] * d[2];
        nearest[i] = std::min(nearest[i], dist);
      }
      selected.push_back(std::max_element(nearest.begin(), nearest.end()) -
                         nearest.begin());
    }
  }
  auto output = at::empty({int64_t(selected.size()), 3}, at::kFloat),
       out_ids = at::empty({int64_t(selected.size())}, at::kInt);
  for (size_t i = 0; i < selected.size(); ++i) {
    for (int j = 0; j < 3; ++j)
      output.data_ptr<float>()[i * 3 + j] = points[selected[i]][j];
    out_ids.data_ptr<int>()[i] = ids[selected[i]];
  }
  return {output, out_ids};
}
} // namespace umr
