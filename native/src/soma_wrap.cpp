#include "umr/soma_wrap.hpp"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
namespace umr {
namespace {
std::filesystem::path expand(std::filesystem::path p) {
  auto s = p.string();
  if (s == "~" || s.starts_with("~/"))
    if (auto h = std::getenv("HOME"))
      return std::filesystem::path(h) / s.substr(s.size() == 1 ? 1 : 2);
  return p;
}
} // namespace
LocalMesh read_segment_obj(const std::filesystem::path &path) {
  std::ifstream in(path);
  if (!in)
    throw Error("FileNotFoundError", path.string());
  LocalMesh mesh;
  std::vector<std::vector<int>> polygons;
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream row(line);
    std::string key;
    row >> key;
    if (key == "v") {
      double x, y, z;
      if (!(row >> x >> y >> z))
        throw Error("ValueError", "Invalid OBJ vertex");
      mesh.vertices.push_back({float(x), float(y), float(z)});
    } else if (key == "f") {
      std::vector<int> f;
      std::string token;
      while (row >> token) {
        if (token.starts_with('#'))
          break;
        auto v = token.substr(0, token.find('/'));
        size_t used = 0;
        int id = std::stoi(v, &used);
        if (used != v.size())
          throw Error("ValueError", "Invalid OBJ index");
        f.push_back(id > 0 ? id - 1 : id);
      }
      if (f.size() >= 3)
        polygons.push_back(std::move(f));
    }
  }
  if (in.bad())
    throw Error("OSError", "OBJ read failed");
  // Trimesh's homogeneous quad fast path stacks all first halves before
  // seconds; mixed polygon input takes its per-line fallback, retaining line
  // order.
  bool quads =
      !polygons.empty() && std::all_of(polygons.begin(), polygons.end(),
                                       [](auto &f) { return f.size() == 4; });
  auto add = [&](int a, int b, int c) {
    Face f{a, b, c};
    for (auto &id : f) {
      if (id < 0)
        id += mesh.vertices.size();
      if (id < 0 || size_t(id) >= mesh.vertices.size())
        throw Error("IndexError", "OBJ vertex index out of bounds");
    }
    mesh.faces.push_back(f);
  };
  if (quads) {
    for (auto &f : polygons)
      add(f[0], f[1], f[2]);
    for (auto &f : polygons)
      add(f[2], f[3], f[0]);
  } else
    for (auto &f : polygons) {
      if (f.size() == 4) {
        add(f[0], f[1], f[2]);
        add(f[2], f[3], f[0]);
      } else
        for (size_t j = 1; j + 1 < f.size(); ++j)
          add(f[0], f[j], f[j + 1]);
    }
  return mesh;
}
std::filesystem::path soma_wrap_assets(const std::filesystem::path &root) {
  namespace fs = std::filesystem;
  std::vector<fs::path> roots;
  if (auto p = std::getenv("UMR_SOMA_SMPLX_ASSETS_PATH"); p && *p) {
    auto q = expand(p);
    roots.push_back(q.filename() == "SMPLX" ? q : q / "SMPLX");
  }
  if (auto p = std::getenv("UMR_SOMA_ASSETS_PATH"); p && *p)
    roots.push_back(expand(p) / "SMPLX");
  for (auto p : {root / "sample_data/soma/soma_assets",
                 root / "sample_data/bones-seed/soma_assets",
                 root.parent_path().parent_path() / "SOMA-X/assets"})
    roots.push_back(p / "SMPLX");
  for (auto &p : roots)
    if (fs::exists(p / "base_body.obj") && fs::exists(p / "SOMA_wrap.obj"))
      return p;
  throw Error("FileNotFoundError",
              "Could not find SOMA-X SMPLX correspondence assets");
}
SomaWrapLabels soma_wrap_labels(const std::filesystem::path &assets,
                                const std::vector<int> &parts) {
  auto base = read_segment_obj(assets / "base_body.obj"),
       wrap = read_segment_obj(assets / "SOMA_wrap.obj");
  if (base.faces.size() != parts.size())
    throw Error("ValueError",
                "SMPLX base_body faces do not match segmentation");
  auto binding =
      bind_points_to_mesh(wrap.vertices, base.vertices, base.faces, 32);
  SomaWrapLabels out;
  out.errors = std::move(binding.errors);
  for (auto id : binding.face_ids)
    out.vertices.push_back(parts.at(id));
  return out;
}
std::vector<int> majority_face_labels(const std::vector<Face> &faces,
                                      const std::vector<int> &vertices) {
  std::vector<int> out;
  for (auto f : faces) {
    std::map<int, int> counts;
    for (auto i : f) {
      if (i < 0 || size_t(i) >= vertices.size())
        throw Error("IndexError", "SOMA face vertex label out of bounds");
      int id = vertices[i];
      if (id < 0)
        throw Error("ValueError", "Negative segment label");
      if (id)
        ++counts[id];
    }
    int best = 0, n = 0;
    for (auto [id, count] : counts)
      if (count > n) {
        best = id;
        n = count;
      }
    out.push_back(best);
  }
  return out;
}
} // namespace umr
