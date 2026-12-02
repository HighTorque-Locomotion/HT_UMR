#include "umr/lqr.hpp"
#include "umr/array.hpp"
#include <cstring>
#include <map>
template <class T> std::vector<T> values(const umr::Array &a) {
  std::vector<T> v(a.nbytes / sizeof(T));
  std::memcpy(v.data(), a.data, a.nbytes);
  return v;
}
int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  char error[4096];
  auto *m = mj_loadXML(argv[1], nullptr, error, sizeof(error));
  if (!m)
    throw std::runtime_error(error);
  std::map<std::string, umr::Array> a;
  for (auto &[k, v] : umr::load_cache(argv[2]))
    a[k] = v;
  auto params = values<double>(a.at("params"));
  umr::LqrOptions options{params[0],
                          params[1],
                          params[2],
                          params[3],
                          static_cast<bool>(params[4]),
                          static_cast<int>(params[5]),
                          static_cast<int>(params[6])};
  std::vector<umr::JointLimit> limits;
  if (a.contains("limits")) {
    auto v = values<double>(a.at("limits"));
    for (size_t i = 0; i < v.size(); i += 5)
      limits.push_back({static_cast<int>(v[i]), static_cast<int>(v[i + 1]),
                        static_cast<int>(v[i + 2]), v[i + 3], v[i + 4]});
  }
  auto result =
      umr::lqr_smooth(m, values<double>(a.at("qpos")), a.at("qpos").shape.at(0),
                      values<int>(a.at("columns")), limits, options);
  umr::Cache out;
  auto add = [&](const char *key, const auto &v, const char *dtype,
                 std::vector<size_t> shape, bool f = false) {
    std::vector<std::byte> b(v.size() * sizeof(v[0]));
    std::memcpy(b.data(), v.data(), b.size());
    out.emplace_back(key, umr::make_array(dtype, shape, f, std::move(b)));
  };
  add("qpos", result.qpos, "<f8", a.at("qpos").shape);
  add("values", result.system.values, "<f8", {result.system.values.size()});
  add("rows", result.system.rows, "<i4", {result.system.rows.size()});
  add("colptr", result.system.colptr, "<i4", {result.system.colptr.size()});
  add("rhs", result.rhs, "<f8", {result.rhs.size()});
  umr::save_cache(argv[3], out);
  mj_deleteModel(m);
}
