#include "umr/proximity.hpp"
#include "umr/kdtree.hpp"
#include "umr/numerics.hpp"
#include "umr/sort.hpp"
#include "umr/value.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <limits>
#include <numeric>
#include <stdexcept>
// libspatialindex 2.1 C ABI, also used by the reference Rtree 1.x wrapper.
extern "C" {
char *Error_GetLastErrorMsg();
void Index_Free(void *);
void *IndexProperty_Create();
void IndexProperty_Destroy(void *);
int IndexProperty_SetDimension(void *, uint32_t);
int IndexProperty_SetIndexStorage(void *, int);
void *Index_CreateWithStream(void *,
                             int (*)(int64_t *, double **, double **,
                                     uint32_t *, unsigned char **, size_t *));
void Index_Destroy(void *);
int Index_Intersects_id(void *, double *, double *, uint32_t, int64_t **, uint64_t *);
int Index_Intersects_id_v(void *, int64_t, uint32_t, uint64_t, uint64_t,
                          uint64_t, void *, void *, void *, void *, int64_t *);
}
namespace umr {
namespace {
Vec3 sub(const Vec3 &a, const Vec3 &b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
Vec3 cross(const Vec3 &a, const Vec3 &b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
std::vector<double> squared(const std::vector<Vec3> &v) {
  std::vector<Vec3> p = v;
  for (auto &a : p)
    for (auto &x : a)
      x *= x;
  double ones[3] = {1, 1, 1};
  return matmul({reinterpret_cast<double *>(p.data()), p.size(), 3, 3, 1},
                {ones, 3, 1, 1, 1});
}
struct Stream {
  std::vector<Vec3> lo, hi;
  size_t next = 0;
};
thread_local Stream *stream = nullptr;
int next_box(int64_t *id, double **lo, double **hi, uint32_t *dim,
             unsigned char **data, size_t *len) {
  if (stream->next == stream->lo.size())
    return -1;
  auto i = stream->next++;
  *id = i;
  *lo = stream->lo[i].data();
  *hi = stream->hi[i].data();
  *dim = 3;
  *data = nullptr;
  *len = 0;
  return 0;
}
// The C stream callback is thread-local, and must be restored even if an
// allocation failure escapes construction of the index.
struct StreamScope {
  Stream *previous;
  explicit StreamScope(Stream &value) : previous(stream) { stream = &value; }
  ~StreamScope() { stream = previous; }
};
struct Candidates {
  std::vector<int64_t> ids;
  std::vector<uint64_t> counts;
};
Candidates vector_candidates(void *tree, std::vector<Vec3> &mins,
                             std::vector<Vec3> &maxs) {
  const size_t n = mins.size();
  Candidates result;
  if (n > size_t(std::numeric_limits<int64_t>::max()) ||
      n > result.ids.max_size() / 2)
    throw std::length_error("RTree query batch is too large");
  result.ids.resize(2 * n);
  result.counts.resize(n);
  size_t offn = 0, offi = 0;
  while (offn < n) {
    int64_t nr = 0;
    const int error = Index_Intersects_id_v(
        tree, n - offn, 3, result.ids.size() - offi, 3, 1,
        mins.data() + offn, maxs.data() + offn,
        result.ids.data() + offi, result.counts.data() + offn, &nr);
    if (error || nr < 0 || uint64_t(nr) > n - offn)
      throw std::runtime_error("RTree intersection failure");
    for (int64_t j = 0; j < nr; ++j) {
      const auto count = result.counts[offn + size_t(j)];
      if (count > result.ids.size() - offi)
        throw std::runtime_error("RTree returned invalid candidate counts");
      offi += size_t(count);
    }
    offn += size_t(nr);
    if (offn < n) {
      const auto needed = result.counts[offn];
      if (result.ids.size() > result.ids.max_size() / 2 ||
          needed > result.ids.max_size() - 2 * result.ids.size())
        throw std::length_error("RTree candidate capacity overflow");
      const size_t capacity = 2 * result.ids.size() + size_t(needed);
      if (capacity <= result.ids.size())
        throw std::runtime_error("RTree candidate query made no progress");
      result.ids.resize(capacity);
    }
  }
  result.ids.resize(offi);
  return result;
}
Candidates scalar_candidates(void *tree, std::vector<Vec3> &mins,
                             std::vector<Vec3> &maxs) {
  Candidates result;
  result.counts.reserve(mins.size());
  for (size_t i = 0; i < mins.size(); ++i) {
    int64_t *raw = nullptr;
    uint64_t count = 0;
    const int error = Index_Intersects_id(tree, mins[i].data(), maxs[i].data(),
                                         3, &raw, &count);
    // The C API owns this allocation, even when returning an error.
    std::unique_ptr<int64_t, decltype(&Index_Free)> ids(raw, Index_Free);
    if (error || (count && !raw))
      throw std::runtime_error("RTree scalar intersection failure");
    if (count > result.ids.max_size() - result.ids.size())
      throw std::length_error("RTree scalar candidate capacity overflow");
    result.counts.push_back(count);
    if (count) result.ids.insert(result.ids.end(), raw, raw + size_t(count));
  }
  return result;
}
} // namespace
ClippedMesh clip_region_mesh(const std::vector<Vec3> &vertices,
                             const std::vector<Face> &faces, int geom,
                             const Vec3 &lo, const Vec3 &hi) {
  ClippedMesh out;
  std::vector<std::array<Vec3, 3>> outside;
  auto append = [&](const std::array<Vec3, 3> &t) {
    int n = out.vertices.size();
    out.vertices.insert(out.vertices.end(), t.begin(), t.end());
    out.faces.push_back({n, n + 1, n + 2});
    out.geoms.push_back(geom);
  };
  for (auto f : faces) {
    std::array<Vec3, 3> t = {vertices.at(f[0]), vertices.at(f[1]),
                             vertices.at(f[2])};
    bool keep = true, inside = true;
    for (int a = 0; a < 3; ++a) {
      keep &= std::max({t[0][a], t[1][a], t[2][a]}) >= lo[a] - 1e-9 &&
              std::min({t[0][a], t[1][a], t[2][a]}) <= hi[a] + 1e-9;
      for (auto &p : t)
        inside &= p[a] >= lo[a] - 1e-9 && p[a] <= hi[a] + 1e-9;
    }
    if (keep) {
      if (inside)
        append(t);
      else
        outside.push_back(t);
    }
  }
  for (auto &t : outside) {
    std::vector<Vec3> poly(t.begin(), t.end());
    for (int axis = 0; axis < 3; ++axis)
      for (int side = 0; side < 2; ++side) {
        double bound = side ? hi[axis] : lo[axis], sign = side ? -1 : 1;
        if (!std::isfinite(bound) || poly.empty())
          continue;
        std::vector<Vec3> next;
        for (size_t i = 0; i < poly.size(); ++i) {
          auto &a = poly[i];
          auto &b = poly[(i + 1) % poly.size()];
          double da = sign * (a[axis] - bound), db = sign * (b[axis] - bound);
          if (da >= -1e-10)
            next.push_back(a);
          if ((da >= 0) != (db >= 0)) {
            Vec3 p;
            for (int k = 0; k < 3; ++k)
              p[k] = a[k] + (b[k] - a[k]) * da / (da - db);
            next.push_back(p);
          }
        }
        poly = std::move(next);
      }
    for (size_t i = 1; i + 1 < poly.size(); ++i) {
      auto c = cross(sub(poly[i], poly[0]), sub(poly[i + 1], poly[0]));
      if (norm3(c.data()) > 1e-12)
        append({poly[0], poly[i], poly[i + 1]});
    }
  }
  return out;
}
SurfaceProjection project_surface(const std::vector<Vec3> &vertices,
                                  const std::vector<Face> &faces,
                                  const std::vector<Vec3> &queries,
                                  ProximityOptions options) {
  SurfaceProjection out;
  if (queries.empty())
    return out;
  if (faces.empty())
    throw std::invalid_argument("empty triangle surface");
  Stream boxes;
  std::vector<bool> referenced(vertices.size());
  std::vector<std::array<Vec3, 3>> triangles;
  std::vector<Vec3> crosses;
  for (auto f : faces) {
    std::array<Vec3, 3> t;
    for (int j = 0; j < 3; ++j) {
      t[j] = vertices.at(f[j]);
      referenced.at(f[j]) = true;
    }
    triangles.push_back(t);
    Vec3 lo, hi;
    for (int k = 0; k < 3; ++k) {
      lo[k] = std::min({t[0][k], t[1][k], t[2][k]});
      hi[k] = std::max({t[0][k], t[1][k], t[2][k]});
    }
    boxes.lo.push_back(lo);
    boxes.hi.push_back(hi);
    crosses.push_back(cross(sub(t[1], t[0]), sub(t[2], t[1])));
  }
  auto norms = squared(crosses);
  out.normals.resize(faces.size());
  for (size_t i = 0; i < faces.size(); ++i) {
    double n = std::sqrt(norms[i]);
    if (n > 1e-13) {
      double inv = 1. / n;
      for (int k = 0; k < 3; ++k)
        out.normals[i][k] = crosses[i][k] * inv;
    }
  }
  std::unique_ptr<void, decltype(&IndexProperty_Destroy)> property(
      IndexProperty_Create(), IndexProperty_Destroy);
  if (!property || IndexProperty_SetDimension(property.get(), 3) ||
      IndexProperty_SetIndexStorage(property.get(), 0))
    throw std::runtime_error("RTree property failure");
  void *raw;
  {
    StreamScope callback_stream(boxes);
    raw = Index_CreateWithStream(property.get(), next_box);
  }
  std::unique_ptr<void, decltype(&Index_Destroy)> tree(raw, Index_Destroy);
  if (!tree) {
    std::unique_ptr<char, decltype(&Index_Free)> msg(Error_GetLastErrorMsg(), Index_Free);
    std::string error = msg ? msg.get() : "unknown";
    throw std::runtime_error("RTree stream construction failure: " + error);
  }
  std::vector<Vec3> refs;
  for (size_t i = 0; i < vertices.size(); ++i)
    if (referenced[i])
      refs.push_back(vertices[i]);
  KDTree kd(refs);
  // Avoid 16 * face_count overflow. This integer division is exactly the
  // original floor(limit / (16 * face_count)), with a minimum chunk of one.
  const uint64_t chunk_limit = std::max<uint64_t>(
      1, (options.candidate_memory_limit / 16) / faces.size());
  const size_t chunk = size_t(std::min<uint64_t>(chunk_limit, queries.size()));
  std::vector<uint64_t> counts(queries.size());
  for (size_t start = 0; start < queries.size();) {
    const size_t n = std::min(chunk, queries.size() - start);
    std::vector<Vec3> query(queries.begin() + start, queries.begin() + start + n);
    auto nearest = kd.query(query, 1);
    std::vector<Vec3> mins(n), maxs(n);
    for (size_t i = 0; i < n; ++i) {
      auto d = sub(query[i], refs[nearest[i]]);
      double distance =
          std::sqrt((d[0] * d[0] + d[1] * d[1]) + d[2] * d[2]) + 1e-8;
      for (int k = 0; k < 3; ++k) {
        mins[i][k] = query[i][k] - distance;
        maxs[i][k] = query[i][k] + distance;
      }
    }
    Candidates candidates;
    try {
      candidates = vector_candidates(tree.get(), mins, maxs);
    } catch (const std::exception &) {
      // Trimesh retries this chunk with scalar intersections when the vector
      // API (including its candidate allocation) fails. Retry exactly once;
      // a scalar allocation/query failure propagates, never loops.
      candidates = scalar_candidates(tree.get(), mins, maxs);
    }
    // Python checks accumulated candidate bytes after each complete chunk and
    // before appending it. Division prevents overflow in total * 400.
    const uint64_t allowed = options.candidate_memory_limit / 400;
    if (out.candidate_ids.size() > allowed ||
        candidates.ids.size() > allowed - out.candidate_ids.size()) {
      const auto total = uint64_t(out.candidate_ids.size()) + uint64_t(candidates.ids.size());
      throw Error("MemoryError", std::to_string(total) +
                  " candidate faces exceeds `_MEMORY_LIMIT`");
    }
    if (candidates.ids.size() > out.candidate_ids.max_size() - out.candidate_ids.size())
      throw std::length_error("RTree combined candidate capacity overflow");
    out.candidate_ids.insert(out.candidate_ids.end(), candidates.ids.begin(), candidates.ids.end());
    std::copy(candidates.counts.begin(), candidates.counts.end(), counts.begin() + start);
    start += n;
  }
  out.candidate_counts.assign(counts.begin(), counts.end());
  std::vector<std::array<Vec3, 3>> candidate_triangles;
  std::vector<Vec3> points;
  for (size_t i = 0, offset = 0; i < queries.size(); ++i)
    for (size_t j = 0; j < counts[i]; ++j, ++offset) {
      candidate_triangles.push_back(triangles.at(out.candidate_ids[offset]));
      points.push_back(queries[i]);
    }
  auto close = closest_triangle_points(candidate_triangles, points);
  std::vector<Vec3> vectors(points.size());
  for (size_t i = 0; i < points.size(); ++i)
    vectors[i] = sub(points[i], close[i]);
  auto distances = squared(vectors);
  for (size_t i = 0, offset = 0; i < queries.size(); offset += counts[i++]) {
    if (!counts[i])
      throw std::runtime_error("no nearby triangle");
    std::vector<double> d(distances.begin() + offset,
                          distances.begin() + offset + counts[i]);
    auto order = argsort(d);
    size_t a = offset + order[0],
           b = offset + order[std::min<size_t>(1, order.size() - 1)],
           chosen = a;
    if (std::abs(distances[a] - distances[b]) < 1e-8 &&
        std::abs(distances[a]) > 1e-8 && std::abs(distances[b]) > 1e-8) {
      auto ndot = [&](size_t j) {
        Vec3 products;
        double len = std::sqrt(distances[j]);
        for (int k = 0; k < 3; ++k)
          products[k] =
              out.normals[out.candidate_ids[j]][k] * (vectors[j][k] / len);
        return (products[0] + products[1]) + products[2];
      };
      if (ndot(b) > ndot(a))
        chosen = b;
    }
    out.points.push_back(close[chosen]);
    out.distances.push_back(std::sqrt(distances[chosen]));
    out.faces.push_back(out.candidate_ids[chosen]);
  }
  return out;
}
} // namespace umr
