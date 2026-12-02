#include "umr/source_cache.hpp"
#include <cstring>
#include <map>
template <class T> std::vector<T> values(const umr::Array &a) {
  std::vector<T> v(a.nbytes / sizeof(T));
  std::memcpy(v.data(), a.data, a.nbytes);
  return v;
}
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  std::map<std::string, umr::Array> a;
  for (auto &[k, v] : umr::load_cache(argv[1]))
    a[k] = v;
  auto left = values<std::array<float, 3>>(a.at("left")),
       right = values<std::array<float, 3>>(a.at("right"));
  std::vector<double> smpl, soma;
  for (size_t i = 0; i < left.size(); ++i) {
    auto q = umr::source_heading(left[i], right[i], false);
    smpl.insert(smpl.end(), q.begin(), q.end());
    q = umr::source_heading(left[i], right[i], true);
    soma.insert(soma.end(), q.begin(), q.end());
  }
  auto ref = values<std::array<float, 3>>(a.at("reference"));
  auto ids = values<int>(a.at("ids"));
  auto source = values<umr::Vec3>(a.at("source"));
  auto rotations = values<float>(a.at("rotations"));
  auto normals =
      umr::transport_cached_normals(rotations.data(), ref, ids, source);
  umr::Cache out;
  auto add = [&](const char *key, const auto &v, std::vector<size_t> shape) {
    std::vector<std::byte> b(v.size() * sizeof(v[0]));
    std::memcpy(b.data(), v.data(), b.size());
    out.emplace_back(key, umr::make_array("<f8", shape, false, std::move(b)));
  };
  add("smpl", smpl, {left.size(), 4});
  add("soma", soma, {left.size(), 4});
  add("normals", normals, {normals.size(), 3});
  umr::save_cache(argv[2], out);
}
