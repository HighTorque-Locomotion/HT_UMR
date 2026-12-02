#include "umr/legacy_random.hpp"
#include "umr/array.hpp"
#include <cstring>
int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  umr::LegacyRandom numpy(std::stoull(argv[1])),
      python(std::stoull(argv[1]), true);
  umr::Cache result;
  auto add = [&](const char *key, const auto &v, const char *dtype) {
    std::vector<std::byte> bytes(v.size() * sizeof(v[0]));
    std::memcpy(bytes.data(), v.data(), bytes.size());
    result.emplace_back(
        key, umr::make_array(dtype, {v.size()}, false, std::move(bytes)));
  };
  std::vector<double> uniform, normal, py;
  for (int i = 0; i < 1001; ++i)
    uniform.push_back(numpy.uniform());
  for (int i = 0; i < 1001; ++i)
    normal.push_back(numpy.normal());
  auto perm = numpy.permutation(std::stoull(argv[2]));
  std::vector<int64_t> choices;
  for (int i = 0; i < 1001; ++i)
    choices.push_back(numpy.interval(std::stoull(argv[2]) - 1));
  for (int i = 0; i < 1001; ++i) {
    normal.push_back(numpy.normal());
    uniform.push_back(numpy.uniform());
    py.push_back(-.05 + (.05 - (-.05)) * python.uniform());
  }
  add("uniform", uniform, "<f8");
  add("normal", normal, "<f8");
  add("python", py, "<f8");
  add("permutation", perm, "<i8");
  add("choices", choices, "<i8");
  umr::save_cache(argv[3], result);
}
