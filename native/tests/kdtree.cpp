#include "umr/kdtree.hpp"
#include "umr/array.hpp"
#include "umr/int_set.hpp"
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
  auto vertices = values<umr::Vec3>(a.at("vertices")),
       points = values<umr::Vec3>(a.at("points"));
  umr::KDTree tree(vertices);
  size_t k = std::min<size_t>(24, vertices.size());
  auto indices = tree.query(points, k);
  umr::FaceSet set;
  for (int x : values<int>(a.at("faces")))
    set.add(x);
  auto order = set.values();
  umr::Cache out;
  auto add = [&](const char *key, const auto &v, const char *dtype,
                 std::vector<size_t> shape) {
    std::vector<std::byte> b(v.size() * sizeof(v[0]));
    std::memcpy(b.data(), v.data(), b.size());
    out.emplace_back(key, umr::make_array(dtype, shape, false, std::move(b)));
  };
  add("indices", indices, "<i8", {points.size(), k});
  add("set_order", order, "<i4", {order.size()});
  umr::save_cache(argv[2], out);
}
