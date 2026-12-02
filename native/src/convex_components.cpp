#include "umr/convex_components.hpp"
#include "umr/mesh_process.hpp"
#include "umr/sort.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
namespace umr {
namespace {
using Edge = std::array<int32_t, 2>;
struct Occurrence {
  size_t face;
  Edge direction;
};
using Edges = std::map<Edge, std::vector<Occurrence>>;
Edges edges(const ConvexMesh &m) {
  Edges e;
  for (size_t i = 0; i < m.faces.size(); ++i)
    for (size_t j = 0; j < 3; ++j) {
      Edge d{m.faces[i][j], m.faces[i][(j + 1) % 3]}, key = d;
      std::sort(key.begin(), key.end());
      e[key].push_back({i, d});
    }
  return e;
}
bool watertight(const ConvexMesh &m) {
  auto e = edges(m);
  return !e.empty() && std::all_of(e.begin(), e.end(), [](auto &x) {
    return x.second.size() == 2;
  });
}
void fill_holes(ConvexMesh &m) {
  if (m.faces.size() < 4 || watertight(m))
    return;
  auto all = edges(m);
  std::vector<std::pair<Edge, Edge>> boundary;
  for (auto &[key, occ] : all)
    if (occ.size() == 1)
      boundary.emplace_back(key, occ[0].direction);
  std::sort(boundary.begin(), boundary.end(), [](auto &a, auto &b) {
    return std::pair(a.first[1], a.first[0]) <
           std::pair(b.first[1], b.first[0]);
  });
  if (boundary.size() < 3)
    return;
  std::map<int32_t, std::vector<int32_t>> adjacent;
  std::vector<int32_t> nodes;
  std::set<Edge> ordered;
  auto add = [&](int32_t a, int32_t b) {
    if (!adjacent.contains(a))
      nodes.push_back(a);
    auto &v = adjacent[a];
    if (std::find(v.begin(), v.end(), b) == v.end())
      v.push_back(b);
  };
  for (auto &[key, d] : boundary) {
    add(d[0], d[1]);
    add(d[1], d[0]);
    ordered.insert(d);
  }
  std::set<int32_t> remaining(nodes.begin(), nodes.end());
  std::vector<std::vector<int32_t>> cycles;
  while (!remaining.empty()) {
    int32_t root = 0;
    for (auto i = nodes.rbegin(); i != nodes.rend(); ++i)
      if (remaining.contains(*i)) {
        root = *i;
        break;
      }
    std::vector<int32_t> stack{root};
    std::map<int32_t, int32_t> pred{{root, root}};
    std::map<int32_t, std::set<int32_t>> used{{root, {}}};
    while (!stack.empty()) {
      auto z = stack.back();
      stack.pop_back();
      for (auto nbr : adjacent[z]) {
        if (!used.contains(nbr)) {
          pred[nbr] = z;
          stack.push_back(nbr);
          used[nbr] = {z};
        } else if (nbr == z)
          cycles.push_back({z});
        else if (!used[z].contains(nbr)) {
          auto &pn = used[nbr];
          std::vector<int32_t> cycle{nbr, z};
          auto p = pred[z];
          while (!pn.contains(p)) {
            cycle.push_back(p);
            p = pred[p];
          }
          cycle.push_back(p);
          cycles.push_back(cycle);
          used[nbr].insert(z);
        }
      }
    }
    for (auto &[k, v] : pred)
      remaining.erase(k);
  }
  std::vector<std::array<int32_t, 3>> faces;
  for (auto &c : cycles)
    if (c.size() == 3)
      faces.push_back({c[0], c[1], c[2]});
  for (auto &c : cycles)
    if (c.size() == 4)
      faces.push_back({c[0], c[1], c[2]});
  for (auto &c : cycles)
    if (c.size() == 4)
      faces.push_back({c[2], c[3], c[0]});
  for (auto &f : faces) {
    bool reverse = false;
    for (int i = 0; i < 3; ++i)
      reverse = reverse || ordered.contains({f[i], f[(i + 1) % 3]});
    if (reverse)
      std::reverse(f.begin(), f.end());
    m.faces.push_back(f);
  }
}
std::array<double, 3> sub(const std::array<double, 3> &a,
                          const std::array<double, 3> &b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
bool convex(const ConvexMesh &m) {
  if (!watertight(m))
    return false;
  std::vector<std::array<double, 3>> normals;
  std::vector<bool> nonzero;
  for (auto &f : m.faces) {
    auto a = sub(m.vertices[f[1]], m.vertices[f[0]]),
         b = sub(m.vertices[f[2]], m.vertices[f[1]]);
    std::array<double, 3> c{a[1] * b[2] - a[2] * b[1],
                            a[2] * b[0] - a[0] * b[2],
                            a[0] * b[1] - a[1] * b[0]};
    double norm = std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
    nonzero.push_back(norm * .5 > 1e-13);
    for (auto &x : c)
      x = norm > 1e-13 ? x / norm : 0.;
    normals.push_back(c);
  }
  auto lo = m.vertices[0], hi = lo;
  for (auto &v : m.vertices)
    for (int k = 0; k < 3; ++k) {
      lo[k] = std::min(lo[k], v[k]);
      hi[k] = std::max(hi[k], v[k]);
    }
  auto ext = sub(hi, lo);
  double threshold =
      1e-5 * std::sqrt(ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]);
  bool any = false;
  for (auto &[edge, occ] : edges(m)) {
    auto a = std::min(occ[0].face, occ[1].face),
         b = std::max(occ[0].face, occ[1].face);
    if (a == b || !nonzero[a] || !nonzero[b])
      continue;
    int32_t unshared = -1;
    for (auto i : m.faces[b])
      if (i != edge[0] && i != edge[1]) {
        if (unshared != -1) {
          unshared = -1;
          break;
        }
        unshared = i;
      }
    if (unshared < 0)
      unshared = m.vertices.size() - 1;
    auto delta = sub(m.vertices[unshared], m.vertices[edge[0]]);
    double projection = delta[0] * normals[a][0] + delta[1] * normals[a][1] +
                        delta[2] * normals[a][2];
    if (!(projection < threshold))
      return false;
    any = true;
  }
  return any;
}
} // namespace
std::optional<std::vector<ConvexMesh>>
exact_convex_components(const ConvexMesh &input) {
  AttributedMesh p;
  p.mesh = input;
  process_collision_mesh(p);
  auto &m = p.mesh;
  std::vector<size_t> parents(m.faces.size());
  std::iota(parents.begin(), parents.end(), 0);
  auto find = [&](size_t i) {
    while (parents[i] != i) {
      parents[i] = parents[parents[i]];
      i = parents[i];
    }
    return i;
  };
  for (auto &[edge, occ] : edges(m))
    if (occ.size() == 2) {
      auto a = find(occ[0].face), b = find(occ[1].face);
      parents[std::max(a, b)] = std::min(a, b);
    }
  std::map<size_t, std::vector<size_t>> groups;
  std::vector<double> labels(m.faces.size());
  for (size_t i = 0; i < labels.size(); ++i)
    labels[i] = find(i);
  for (size_t i : argsort(labels))
    groups[find(i)].push_back(i);
  std::vector<ConvexMesh> out;
  for (auto &[label, faces] : groups) {
    std::set<int32_t> used;
    for (auto id : faces)
      for (auto v : m.faces[id])
        used.insert(v);
    std::map<int32_t, int32_t> inverse;
    ConvexMesh part;
    for (auto i : used) {
      inverse[i] = part.vertices.size();
      part.vertices.push_back(m.vertices[i]);
    }
    for (auto i : faces) {
      auto f = m.faces[i];
      for (auto &v : f)
        v = inverse[v];
      part.faces.push_back(f);
    }
    fill_holes(part);
    if (!convex(part))
      return {};
    out.push_back(std::move(part));
  }
  if (out.empty())
    return {};
  return out;
}
} // namespace umr
