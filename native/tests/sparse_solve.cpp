#include "umr/sparse_solve.hpp"
#include "umr/array.hpp"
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
  auto &rhs = a.at("rhs");
  int n = rhs.shape.at(0), columns = rhs.shape.at(1);
  auto result = umr::sparse_solve({n, values<int>(a.at("colptr")),
                                   values<int>(a.at("rows")),
                                   values<double>(a.at("values"))},
                                  values<double>(rhs), columns);
  std::vector<std::byte> raw(result.size() * 8);
  std::memcpy(raw.data(), result.data(), raw.size());
  umr::save_cache(argv[2],
                  {{"result", umr::make_array("<f8",
                                              {static_cast<size_t>(n),
                                               static_cast<size_t>(columns)},
                                              true, std::move(raw))}});
}
