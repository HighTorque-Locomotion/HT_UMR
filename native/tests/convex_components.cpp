#include "umr/convex_components.hpp"
#include "umr/array.hpp"
#include "umr/coacd.hpp"
#include <cstring>
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  auto cache = umr::load_cache(argv[1]);
  umr::ConvexMesh m;
  for (auto &[k, a] : cache) {
    if (k == "vertices") {
      m.vertices.resize(a.shape[0]);
      std::memcpy(m.vertices.data(), a.data, a.nbytes);
    }
    if (k == "faces") {
      m.faces.resize(a.shape[0]);
      std::memcpy(m.faces.data(), a.data, a.nbytes);
    }
  }
  auto result = umr::exact_convex_components(m);
  auto parts = result.value_or(std::vector<umr::ConvexMesh>{});
  umr::Cache out;
  for (size_t i = 0; i < parts.size(); ++i) {
    auto &p = parts[i];
    std::vector<std::byte> v(p.vertices.size() * 24), f(p.faces.size() * 12);
    std::memcpy(v.data(), p.vertices.data(), v.size());
    std::memcpy(f.data(), p.faces.data(), f.size());
    out.emplace_back(
        "vertices_" + std::to_string(i),
        umr::make_array("<f8", {p.vertices.size(), 3}, false, std::move(v)));
    out.emplace_back(
        "faces_" + std::to_string(i),
        umr::make_array("<i4", {p.faces.size(), 3}, false, std::move(f)));
  }
  umr::save_cache(argv[2], out);
}
