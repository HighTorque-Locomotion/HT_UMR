#include "umr/training_exterior.hpp"
#include "umr/smplx.hpp"
#include <cstring>
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  auto data = umr::load_cache(argv[1]);
  auto get = [&](const char *k) {
    for (auto &[name, a] : data)
      if (name == k)
        return umr::array_tensor(a).contiguous();
    throw std::runtime_error(k);
  };
  for (auto &[key, a] : data)
    if (key == "origins") {
      auto result = umr::training_embree_hits(
          get("vertices"), get("faces"), get("origins"), get("directions"));
      umr::save_cache(argv[2], {{"hits", umr::tensor_array(result)}});
      return 0;
    }
  auto p = get("points"), n = get("normals"), f = get("ids").to(at::kInt);
  std::vector<std::array<double, 3>> points(p.size(0)), normals(p.size(0));
  std::vector<int> ids(p.size(0));
  std::memcpy(points.data(), p.data_ptr<double>(), p.numel() * 8);
  std::memcpy(normals.data(), n.data_ptr<double>(), n.numel() * 8);
  std::memcpy(ids.data(), f.data_ptr<int>(), f.numel() * 4);
  umr::SurfaceSamplingOptions o;
  o.exterior_method = "first_hit";
  umr::Cache trace;
  auto mask = umr::training_exterior_mask(get("vertices").to(at::kDouble),
                                          get("faces").to(at::kInt), points,
                                          normals, ids, o, &trace);
  auto result = at::empty({int64_t(mask.size())}, at::kBool);
  for (size_t i = 0; i < mask.size(); ++i)
    result.data_ptr<bool>()[i] = mask[i];
  trace.emplace_back("mask", umr::tensor_array(result.to(at::kInt)));
  umr::save_cache(argv[2], trace);
}
