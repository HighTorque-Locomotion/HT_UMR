#include "umr/proximity.hpp"
#include "umr/smplx.hpp"
#include <cstring>
#include <iostream>
template <class T>
umr::Array array(const std::vector<T> &v, const char *d,
                 std::vector<size_t> shape) {
  std::vector<std::byte> b(v.size() * sizeof(T));
  std::memcpy(b.data(), v.data(), b.size());
  return umr::make_array(d, shape, false, std::move(b));
}
int main(int argc, char **argv) {
  if (argc != 3 && argc != 5)
    return 2;
  try {
    umr::ProximityOptions options;
    if (argc == 5) {
      if (std::string(argv[3]) != "--memory-limit")
        throw std::invalid_argument("Expected explicit test-only --memory-limit");
      const std::string value = argv[4];
      if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("Memory limit must be an unsigned integer");
      options.candidate_memory_limit = std::stoull(value);
    }
    std::map<std::string, at::Tensor> a;
    for (auto &[key, v] : umr::load_cache(argv[1]))
      a[key] = umr::array_tensor(v);
    auto vectors = [&](const char *k) {
      auto t = a.at(k).to(at::kDouble).contiguous();
      std::vector<umr::Vec3> v(t.numel() / 3);
      std::memcpy(v.data(), t.data_ptr<double>(), v.size() * 24);
      return v;
    };
    auto ft = a.at("faces").to(at::kInt).contiguous();
    std::vector<umr::Face> faces(ft.numel() / 3);
    std::memcpy(faces.data(), ft.data_ptr<int>(), faces.size() * 12);
    auto c = umr::clip_region_mesh(vectors("vertices"), faces,
                                   a.at("geom").item<int>(), vectors("lo")[0],
                                   vectors("hi")[0]);
    std::vector<int64_t> flat;
    for (auto f : c.faces)
      for (auto i : f)
        flat.push_back(i);
    umr::Cache result{
        {"vertices", array(c.vertices, "<f8", {c.vertices.size(), 3})},
        {"faces", array(flat, "<i8", {c.faces.size(), 3})},
        {"geoms", array(c.geoms, "<i8", {c.geoms.size()})}};
    auto query = vectors("queries");
    if (!c.faces.empty() && !query.empty()) {
      auto p = umr::project_surface(c.vertices, c.faces, query, options);
      result.emplace_back("points",
                          array(p.points, "<f8", {p.points.size(), 3}));
      result.emplace_back("distance",
                          array(p.distances, "<f8", {p.distances.size()}));
      result.emplace_back("triangle_id",
                          array(p.faces, "<i8", {p.faces.size()}));
      result.emplace_back("normals",
                          array(p.normals, "<f8", {p.normals.size(), 3}));
      result.emplace_back("candidate_ids", array(p.candidate_ids, "<i8",
                                                 {p.candidate_ids.size()}));
      result.emplace_back(
          "candidate_counts",
          array(p.candidate_counts, "<i8", {p.candidate_counts.size()}));
    }
    umr::save_result_npz(argv[2], result, false);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
