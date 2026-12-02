#include "umr/mesh_process.hpp"
#include "umr/sort.hpp"
#include "umr/value.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
namespace umr {
void process_collision_mesh(AttributedMesh &a) {
  auto &m = a.mesh;
  if (m.faces.empty() || m.vertices.empty())
    return;
  std::vector<bool> finite(m.vertices.size(), true),
      referenced(m.vertices.size(), false);
  for (size_t i = 0; i < m.vertices.size(); ++i)
    for (auto x : m.vertices[i])
      finite[i] = finite[i] && std::isfinite(x);
  std::erase_if(m.faces, [&](auto &f) {
    return !finite.at(f[0]) || !finite.at(f[1]) || !finite.at(f[2]);
  });
  for (auto &f : m.faces)
    for (auto i : f)
      referenced.at(i) = true;
  bool uv = a.uv.size() == m.vertices.size(),
       normals = a.normals.size() == m.vertices.size();
  std::map<std::vector<int64_t>, int32_t> unique;
  std::vector<int32_t> inverse(m.vertices.size());
  AttributedMesh result;
  for (size_t i = 0; i < m.vertices.size(); ++i)
    if (referenced[i]) {
      std::vector<int64_t> key;
      for (double v : m.vertices[i])
        key.push_back(int64_t(std::nearbyint(v * 1e8)));
      if (uv)
        for (double v : a.uv[i])
          key.push_back(int64_t(std::nearbyint(v * 1e4)));
      if (normals)
        for (double v : a.normals[i])
          key.push_back(int64_t(std::nearbyint(v * 1e2)));
      auto [entry, inserted] = unique.emplace(key, result.mesh.vertices.size());
      inverse[i] = entry->second;
      if (inserted) {
        result.mesh.vertices.push_back(m.vertices[i]);
        if (uv)
          result.uv.push_back(a.uv[i]);
        if (normals)
          result.normals.push_back(a.normals[i]);
      }
    }
  result.mesh.faces = m.faces;
  for (auto &f : result.mesh.faces)
    for (auto &i : f)
      i = inverse[i];
  a = std::move(result);
}
AttributedMesh read_collision_obj(const std::filesystem::path &path,
                                  bool process) {
  std::ifstream input(path);
  if (!input)
    throw Error("FileNotFoundError", path.string());
  std::vector<std::array<double, 3>> vertices, normals;
  std::vector<std::array<double, 2>> uv;
  using Corner = std::array<int64_t, 3>;
  std::vector<std::vector<Corner>> polygons;
  std::string line, material;
  std::set<std::string> materials;
  std::vector<std::string> material_order, polygon_materials;
  while (std::getline(input, line)) {
    std::istringstream row(line);
    std::string key;
    row >> key;
    if (key == "v" || key == "vn") {
      std::array<double, 3> p;
      if (!(row >> p[0] >> p[1] >> p[2]))
        throw Error("ValueError", "Invalid OBJ coordinate");
      (key == "v" ? vertices : normals).push_back(p);
    } else if (key == "vt") {
      std::array<double, 2> p;
      if (!(row >> p[0] >> p[1]))
        throw Error("ValueError", "Invalid OBJ UV");
      uv.push_back(p);
    } else if (key == "usemtl") {
      row >> material;
    } else if (key == "f") {
      if (materials.insert(material).second)
        material_order.push_back(material);
      std::vector<Corner> polygon;
      std::string token;
      while (row >> token) {
        if (token.starts_with('#'))
          break;
        Corner corner{INT64_MIN, INT64_MIN, INT64_MIN};
        size_t start = 0;
        for (size_t k = 0; k < 3; ++k) {
          auto end = token.find('/', start);
          auto value =
              token.substr(start, end == std::string::npos ? std::string::npos
                                                           : end - start);
          if (!value.empty()) {
            auto index = std::stoll(value);
            corner[k] = index > 0 ? index - 1 : index;
          }
          if (end == std::string::npos)
            break;
          start = end + 1;
        }
        polygon.push_back(corner);
      }
      if (polygon.size() >= 3) {
        polygons.push_back(polygon);
        polygon_materials.push_back(material);
      }
    }
  }
  auto build = [&](const std::vector<std::vector<Corner>> &polygons) {
    std::vector<std::array<Corner, 3>> faces;
    auto add = [&](auto &p, int a, int b, int c) {
      faces.push_back({p[a], p[b], p[c]});
    };
    bool quads =
        !polygons.empty() && std::all_of(polygons.begin(), polygons.end(),
                                         [](auto &p) { return p.size() == 4; });
    if (quads) {
      for (auto &p : polygons)
        add(p, 0, 1, 2);
      for (auto &p : polygons)
        add(p, 2, 3, 0);
    } else
      for (auto &p : polygons) {
        if (p.size() == 4) {
          add(p, 0, 1, 2);
          add(p, 2, 3, 0);
        } else
          for (size_t i = 1; i + 1 < p.size(); ++i)
            add(p, 0, i, i + 1);
      }
    bool has_uv = !faces.empty() && !uv.empty(),
         has_norm = !faces.empty() && !normals.empty();
    for (auto &f : faces)
      for (auto &c : f) {
        has_uv = has_uv && c[1] != INT64_MIN;
        has_norm = has_norm && c[2] != INT64_MIN;
      }
    auto resolve = [](int64_t i, size_t count) {
      if (i < 0)
        i += count;
      if (i < 0 || size_t(i) >= count)
        throw Error("IndexError", "OBJ index out of bounds");
      return i;
    };
    for (auto &f : faces)
      for (auto &c : f) {
        c[0] = resolve(c[0], vertices.size());
        if (has_uv)
          c[1] = resolve(c[1], uv.size());
        if (has_norm)
          c[2] = resolve(c[2], normals.size());
      }
    AttributedMesh out;
    out.mesh.faces.resize(faces.size());
    if (!has_uv && !has_norm) {
      std::set<int64_t> referenced;
      for (auto &f : faces)
        for (auto &c : f)
          referenced.insert(c[0]);
      std::map<int64_t, int32_t> inverse;
      for (auto i : referenced) {
        inverse[i] = out.mesh.vertices.size();
        out.mesh.vertices.push_back(vertices[i]);
      }
      for (size_t f = 0; f < faces.size(); ++f)
        for (int j = 0; j < 3; ++j)
          out.mesh.faces[f][j] = inverse.at(faces[f][j][0]);
    } else {
      // NumPy hashable_rows packs the vertex/UV/normal columns into uint64.
      size_t cols = 1 + has_uv + has_norm, precision = 64 / cols;
      uint64_t offset = uint64_t(1) << (precision - 1);
      std::map<uint64_t, Corner> unique;
      auto hash = [&](const Corner &c) {
        uint64_t result = 0;
        size_t column = 0;
        for (int k = 0; k < 3; ++k)
          if (k == 0 || (k == 1 && has_uv) || (k == 2 && has_norm)) {
            if (uint64_t(c[k]) >= offset - 1)
              throw Error(
                  "RuntimeError",
                  "Large OBJ attribute hash fallback still being migrated");
            result ^= (uint64_t(c[k]) + offset) << (precision * column++);
          }
        return result;
      };
      for (auto &f : faces)
        for (auto &c : f)
          unique.emplace(hash(c), c);
      std::vector<Corner> pairs;
      std::vector<double> indices;
      for (auto &[key, c] : unique) {
        pairs.push_back(c);
        indices.push_back(c[0]);
      }
      auto order = argsort(indices);
      std::map<uint64_t, int32_t> inverse;
      for (auto index : order) {
        auto c = pairs[index];
        inverse[hash(c)] = out.mesh.vertices.size();
        out.mesh.vertices.push_back(vertices[c[0]]);
        if (has_uv)
          out.uv.push_back(uv[c[1]]);
        if (has_norm)
          out.normals.push_back(normals[c[2]]);
      }
      for (size_t f = 0; f < faces.size(); ++f)
        for (size_t j = 0; j < 3; ++j)
          out.mesh.faces[f][j] = inverse.at(hash(faces[f][j]));
    }
    if (process)
      process_collision_mesh(out);
    // force='mesh' passes through Scene.to_mesh / Trimesh.copy, which drops
    // cached normals after they have participated in the merge above.
    out.normals.clear();
    return out;
  };
  if (materials.size() <= 1)
    return build(polygons);
  AttributedMesh combined;
  for (auto material = material_order.rbegin();
       material != material_order.rend(); ++material) {
    std::vector<std::vector<Corner>> group;
    for (size_t i = 0; i < polygons.size(); ++i)
      if (polygon_materials[i] == *material)
        group.push_back(polygons[i]);
    auto part = build(group);
    auto offset = combined.mesh.vertices.size();
    combined.mesh.vertices.insert(combined.mesh.vertices.end(),
                                  part.mesh.vertices.begin(),
                                  part.mesh.vertices.end());
    for (auto face : part.mesh.faces) {
      for (auto &v : face)
        v += offset;
      combined.mesh.faces.push_back(face);
    }
  }
  return combined;
}
} // namespace umr
