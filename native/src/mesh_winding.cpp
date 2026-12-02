#include "umr/mesh_winding.hpp"
#include "umr/mesh_process.hpp"
#include "umr/sort.hpp"
#include "umr/value.hpp"
#include <algorithm>
#include <deque>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
namespace umr {
namespace {
using Edge = std::array<int32_t, 2>;
struct EdgeOrder {
  bool operator()(const Edge &a, const Edge &b) const {
    return std::pair(a[1], a[0]) < std::pair(b[1], b[0]);
  }
};
struct Occurrence {
  size_t face;
  Edge directed;
};
using EdgeMap = std::map<Edge, std::vector<Occurrence>, EdgeOrder>;
EdgeMap edges(const ConvexMesh &mesh, const std::vector<size_t> &selected) {
  EdgeMap out;
  for (auto f : selected)
    for (size_t j = 0; j < 3; ++j) {
      Edge e{mesh.faces[f][j], mesh.faces[f][(j + 1) % 3]}, key = e;
      std::sort(key.begin(), key.end());
      out[key].push_back({f, e});
    }
  return out;
}
double pairwise(const double *a, size_t n) {
  if (n < 8) {
    double s = -0.;
    for (size_t i = 0; i < n; ++i)
      s += a[i];
    return s;
  }
  if (n <= 128) {
    double r[8];
    std::copy(a, a + 8, r);
    size_t i = 8;
    for (; i < n - (n % 8); i += 8)
      for (size_t j = 0; j < 8; ++j)
        r[j] += a[i + j];
    double s =
        ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i)
      s += a[i];
    return s;
  }
  auto half = (n / 2) & ~size_t(7);
  return pairwise(a, half) + pairwise(a + half, n - half);
}
} // namespace
size_t repair_obj_winding(const std::filesystem::path &path) {
  auto attributed = read_collision_obj(path, false);
  attributed.uv.clear();
  attributed.normals.clear();
  process_collision_mesh(attributed);
  auto &mesh = attributed.mesh;
  if (mesh.faces.empty())
    return 0;
  auto before = mesh.faces;
  std::vector<size_t> all(mesh.faces.size());
  std::iota(all.begin(), all.end(), 0);
  auto grouped = edges(mesh, all);
  std::map<size_t, std::vector<size_t>> graph;
  std::vector<size_t> nodes;
  bool consistent = true;
  auto add = [&](size_t a, size_t b) {
    if (!graph.contains(a))
      nodes.push_back(a);
    auto &adj = graph[a];
    if (std::find(adj.begin(), adj.end(), b) == adj.end())
      adj.push_back(b);
  };
  for (auto &[key, occ] : grouped)
    if (occ.size() == 2) {
      consistent = consistent && occ[0].directed[1] == occ[1].directed[0];
      auto a = std::min(occ[0].face, occ[1].face),
           b = std::max(occ[0].face, occ[1].face);
      if (a != b) {
        add(a, b);
        add(b, a);
      }
    }
  std::set<size_t> visited;
  std::vector<std::vector<size_t>> groups;
  for (auto root : nodes)
    if (!visited.contains(root)) {
      std::deque<size_t> queue{root};
      visited.insert(root);
      std::vector<size_t> group{root};
      while (!queue.empty()) {
        auto a = queue.front();
        queue.pop_front();
        for (auto b : graph[a])
          if (visited.insert(b).second) {
            queue.push_back(b);
            group.push_back(b);
            if (!consistent) {
              auto overlap = edges(mesh, {a, b});
              for (auto &[key, occ] : overlap)
                if (occ.size() == 2) {
                  if (occ[0].directed[0] == occ[1].directed[0])
                    std::reverse(mesh.faces[b].begin(), mesh.faces[b].end());
                  break;
                }
            }
          }
      }
      groups.push_back(group);
    }
  // scipy connected-components labels are sorted by node ID; grouping.group
  // then uses NumPy's non-stable argsort, which also defines reduction order.
  std::sort(groups.begin(), groups.end(), [](auto &a, auto &b) {
    return *std::min_element(a.begin(), a.end()) <
           *std::min_element(b.begin(), b.end());
  });
  std::map<size_t, size_t> label;
  for (size_t i = 0; i < groups.size(); ++i)
    for (auto f : groups[i])
      label[f] = i;
  std::vector<size_t> sorted_nodes;
  std::vector<double> labels;
  for (auto &[f, l] : label) {
    sorted_nodes.push_back(f);
    labels.push_back(l);
  }
  for (auto &group : groups)
    group.clear();
  for (auto i : argsort(labels))
    groups[size_t(labels[i])].push_back(sorted_nodes[i]);
  for (auto &group : groups) {
    if (group.size() < 4)
      continue;
    auto e = edges(mesh, group);
    bool tight = std::all_of(e.begin(), e.end(), [](auto &x) {
      return x.second.size() == 2 &&
             x.second[0].directed[1] == x.second[1].directed[0];
    });
    if (!tight)
      continue;
    std::vector<double> integrals;
    for (auto id : group) {
      auto f = mesh.faces[id];
      auto a = mesh.vertices[f[0]], b = mesh.vertices[f[1]],
           c = mesh.vertices[f[2]];
      auto cross_x =
          (b[1] - a[1]) * (c[2] - b[2]) - (b[2] - a[2]) * (c[1] - b[1]);
      integrals.push_back(cross_x * ((a[0] + b[0]) + c[0]));
    }
    if (pairwise(integrals.data(), integrals.size()) / 6. < 0)
      for (auto f : group)
        std::reverse(mesh.faces[f].begin(), mesh.faces[f].end());
  }
  std::vector<bool> flip;
  size_t count = 0;
  for (size_t i = 0; i < before.size(); ++i) {
    auto reversed = before[i];
    std::reverse(reversed.begin(), reversed.end());
    if (mesh.faces[i] != before[i] && mesh.faces[i] != reversed)
      throw Error("RuntimeError",
                  "OBJ winding repair unexpectedly reordered faces");
    flip.push_back(mesh.faces[i] == reversed);
    count += flip.back();
  }
  if (!count)
    return 0;
  std::ifstream input(path);
  std::string line;
  std::vector<std::string> lines;
  size_t face = 0;
  while (std::getline(input, line)) {
    if (line.starts_with("f ")) {
      std::istringstream row(line);
      std::string token;
      std::vector<std::string> tokens;
      while (row >> token)
        tokens.push_back(token);
      if (face >= flip.size())
        throw Error("RuntimeError", "OBJ winding repair face count mismatch");
      if (flip[face++])
        std::reverse(tokens.begin() + 1, tokens.end());
      line = tokens[0];
      for (size_t i = 1; i < tokens.size(); ++i)
        line += " " + tokens[i];
    }
    lines.push_back(line);
  }
  if (face != flip.size())
    throw Error("RuntimeError", "OBJ winding repair face count mismatch");
  input.close();
  std::ofstream out(path);
  for (auto &l : lines)
    out << l << "\n";
  if (!out)
    throw Error("OSError", "Cannot save repaired OBJ");
  return count;
}
} // namespace umr
