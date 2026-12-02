#include "umr/sort.hpp"
#include "umr/array.hpp"
#include <cstring>
int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  auto c = umr::load_cache(argv[1]);
  auto &a = c[0].second;
  std::vector<double> values(a.nbytes / 8);
  std::memcpy(values.data(), a.data, a.nbytes);
  auto sorted = umr::argsort(values);
  std::vector<size_t> partitioned;
  if (!values.empty())
    partitioned = umr::argpartition(values, std::stoull(argv[3]));
  auto array = [](auto &v) {
    std::vector<std::byte> raw(v.size() * 8);
    std::memcpy(raw.data(), v.data(), raw.size());
    return umr::make_array("<u8", {v.size()}, false, std::move(raw));
  };
  umr::save_cache(argv[2], {{"argsort", array(sorted)},
                            {"argpartition", array(partitioned)}});
  return 0;
}
