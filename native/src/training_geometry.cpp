#include "umr/training_geometry.hpp"
#include "umr/sort.hpp"
#include "umr/value.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <queue>
#include <set>
namespace umr {
namespace {
float pairwise(const float *a, size_t n) {
  if (n < 8) {
    float sum = -0.f;
    for (size_t i = 0; i < n; ++i)
      sum += a[i];
    return sum;
  }
  if (n <= 128) {
    float r[8];
    std::copy_n(a, 8, r);
    size_t i = 8;
    for (; i < n - 7; i += 8)
      for (int j = 0; j < 8; ++j)
        r[j] += a[i + j];
    float sum =
        ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i)
      sum += a[i];
    return sum;
  }
  size_t half = n / 2;
  half -= half % 8;
  return pairwise(a, half) + pairwise(a + half, n - half);
}
float height(at::Tensor points) {
  auto a = points.to(at::kCPU).to(at::kFloat).contiguous();
  if (a.dim() != 2 || a.size(1) != 3 || a.size(0) == 0)
    throw Error("ValueError", "Cannot compute empty point height");
  auto *p = a.data_ptr<float>();
  float lo[3] = {p[0], p[1], p[2]}, hi[3] = {p[0], p[1], p[2]};
  for (int64_t i = 1; i < a.size(0); ++i)
    for (int k = 0; k < 3; ++k) {
      float value = p[i * 3 + k];
      if (std::isnan(value) || value < lo[k])
        lo[k] = value;
      if (std::isnan(value) || value > hi[k])
        hi[k] = value;
    }
  float extent[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
  float largest = extent[0];
  for (int k = 1; k < 3; ++k)
    if (std::isnan(extent[k]) || extent[k] > largest)
      largest = extent[k];
  return double(extent[1]) < .6 * double(largest) ? largest : extent[1];
}
} // namespace
PointNormalization
normalize_training_points(at::Tensor input, const std::string &mode,
                          const std::vector<at::Tensor> &meshes) {
  input = input.to(at::kCPU).to(at::kFloat).contiguous();
  if (input.dim() != 3 || input.size(2) != 3)
    throw Error("ValueError", "Training points require samples x points x 3");
  auto samples = input.size(0), n = input.size(1);
  PointNormalization out{input.clone(), at::zeros({samples, 1, 3}, at::kFloat),
                         at::ones({samples, 1, 1}, at::kFloat)};
  if (mode == "none")
    return out;
  if (mode != "mean_radius" && mode != "per_sample_height")
    throw Error("ValueError", "Unsupported normalization mode: " + mode);
  for (int64_t s = 0; s < samples; ++s) {
    float scale;
    if (mode == "per_sample_height") {
      scale =
          height(s < int64_t(meshes.size()) && meshes[s].defined() ? meshes[s]
                                                                   : input[s]);
      if (scale <= 1e-6)
        throw Error("ValueError", "Cannot compute height for training sample");
    } else {
      std::vector<float> radius(n);
      auto *p = input.data_ptr<float>() + s * n * 3;
      for (int64_t i = 0; i < n; ++i)
        radius[i] =
            std::sqrt((p[i * 3] * p[i * 3] + p[i * 3 + 1] * p[i * 3 + 1]) +
                      p[i * 3 + 2] * p[i * 3 + 2]);
      scale = pairwise(radius.data(), n) / float(n);
    }
    if (scale < 1e-6f)
      scale = 1e-6f;
    out.scales.data_ptr<float>()[s] = scale;
    auto *p = out.points.data_ptr<float>() + s * n * 3;
    for (int64_t i = 0; i < n * 3; ++i)
      p[i] /= scale;
  }
  return out;
}
at::Tensor sort_training_template(at::Tensor input, const std::string &mode) {
  auto points = input.to(at::kCPU).to(at::kFloat).contiguous();
  if (points.dim() != 2 || points.size(1) != 3)
    throw Error("ValueError", "Template points must be Nx3");
  auto result = at::arange(points.size(0), at::kInt);
  if (mode == "none")
    return result;
  std::vector<int> axes;
  for (size_t pos = 0; pos < mode.size();) {
    auto end = mode.find('_', pos);
    auto axis = mode.substr(pos, end == std::string::npos ? end : end - pos);
    if (axis != "x" && axis != "y" && axis != "z")
      throw Error("ValueError", "Unsupported template sort mode: " + mode);
    axes.push_back(axis[0] - 'x');
    if (end == std::string::npos)
      break;
    pos = end + 1;
  }
  if (axes.empty())
    throw Error("ValueError", "Empty template sort mode");
  auto *p = points.data_ptr<float>();
  auto *ids = result.data_ptr<int>();
  std::stable_sort(ids, ids + points.size(0), [&](int a, int b) {
    for (int k : axes) {
      float x = p[a * 3 + k], y = p[b * 3 + k];
      if (std::isnan(x)) {
        if (!std::isnan(y))
          return false;
      } else if (std::isnan(y))
        return true;
      else {
        if (x < y)
          return true;
        if (x > y)
          return false;
      }
    }
    return false;
  });
  return result;
}
at::Tensor training_knn_edges(at::Tensor input, int64_t k) {
  auto points = input.to(at::kCPU).to(at::kFloat).contiguous();
  auto n = points.size(0);
  if (n <= 1 || k <= 0)
    return at::empty({0, 2}, at::kLong);
  k = std::min(k, n - 1);
  auto out = at::empty({n * k, 2}, at::kLong);
  auto *edges = out.data_ptr<int64_t>();
  auto *p = points.data_ptr<float>();
  for (int64_t i = 0; i < n; ++i) {
    std::vector<double> distance(n);
    for (int64_t j = 0; j < n; ++j) {
      float a = p[i * 3] - p[j * 3], b = p[i * 3 + 1] - p[j * 3 + 1],
            c = p[i * 3 + 2] - p[j * 3 + 2];
      distance[j] = (a * a + b * b) + c * c;
    }
    distance[i] = INFINITY;
    auto indices = argpartition(distance, k - 1);
    for (int64_t j = 0; j < k; ++j) {
      edges[(i * k + j) * 2] = i;
      edges[(i * k + j) * 2 + 1] = indices[j];
    }
  }
  return out;
}
at::Tensor training_geodesic_edges(at::Tensor input, at::Tensor vertices,
                                   at::Tensor faces, at::Tensor sample_faces,
                                   int64_t k) {
  auto points = input.to(at::kCPU).to(at::kFloat).contiguous();
  auto n = points.size(0);
  if (n <= 1 || k <= 0)
    return at::empty({0, 2}, at::kLong);
  if (!vertices.defined() || !faces.defined() || !sample_faces.defined())
    throw Error("ValueError",
                "Geodesic edge graph requires dataset mesh metadata.");
  vertices = vertices.to(at::kCPU).to(at::kFloat).contiguous();
  faces = faces.to(at::kCPU).to(at::kInt).contiguous();
  sample_faces = sample_faces.to(at::kCPU).to(at::kInt).contiguous();
  if (sample_faces.numel() != n)
    throw Error("ValueError",
                "sample_face_ids length does not match template points");
  auto nv = vertices.size(0), nf = faces.size(0);
  auto *v = vertices.data_ptr<float>(), *p = points.data_ptr<float>();
  auto *f = faces.data_ptr<int>(), *sf = sample_faces.data_ptr<int>();
  k = std::min(k, n - 1);
  std::set<std::pair<int, int>> unique;
  for (int64_t i = 0; i < nf; ++i)
    for (int j = 0; j < 3; ++j) {
      int a = f[i * 3 + j], b = f[i * 3 + (j + 1) % 3];
      if (a < 0 || b < 0 || a >= nv || b >= nv)
        throw Error("IndexError", "Mesh vertex index out of bounds");
      unique.emplace(std::min(a, b), std::max(a, b));
    }
  // COO to CSR merges repeated entries in float32 before Dijkstra promotes
  // weights to float64. Preserve this step even for degenerate triangles.
  std::vector<std::map<int64_t, float>> graph(nv + n);
  auto distance = [](const float *a, const float *b) {
    float x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
    return std::sqrt((x * x + y * y) + z * z);
  };
  for (auto [a, b] : unique) {
    float w = distance(v + a * 3, v + b * 3);
    graph[a][b] += w;
    graph[b][a] += w;
  }
  for (int64_t i = 0; i < n; ++i) {
    int face = sf[i];
    if (face < 0)
      face += nf;
    if (face < 0 || face >= nf)
      throw Error("IndexError", "Sample face index out of bounds");
    for (int j = 0; j < 3; ++j) {
      int b = f[face * 3 + j];
      float w = distance(p + i * 3, v + b * 3);
      graph[nv + i][b] += w;
      graph[b][nv + i] += w;
    }
  }
  auto output = at::empty({n * k, 2}, at::kLong);
  auto *out = output.data_ptr<int64_t>();
  using Entry = std::pair<double, int64_t>;
  for (int64_t i = 0; i < n; ++i) {
    std::vector<double> dist(nv + n, INFINITY);
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
    dist[nv + i] = 0.;
    queue.emplace(0., nv + i);
    while (!queue.empty()) {
      auto [value, a] = queue.top();
      queue.pop();
      if (value != dist[a])
        continue;
      for (auto [b, w] : graph[a]) {
        double candidate = value + double(w);
        if (candidate < dist[b]) {
          dist[b] = candidate;
          queue.emplace(candidate, b);
        }
      }
    }
    std::vector<double> sample_distance(n);
    for (int64_t j = 0; j < n; ++j)
      sample_distance[j] = float(dist[nv + j]);
    sample_distance[i] = INFINITY;
    auto nearest = argpartition(sample_distance, k - 1);
    for (int64_t j = 0; j < k; ++j) {
      out[(i * k + j) * 2] = i;
      out[(i * k + j) * 2 + 1] = nearest[j];
    }
  }
  return output;
}
} // namespace umr
