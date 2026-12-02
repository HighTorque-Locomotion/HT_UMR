#include "umr/source_contacts.hpp"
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
  auto points = values<umr::Float3>(a.at("points"));
  auto parts = values<int>(a.at("parts")),
       selected = values<int>(a.at("selected"));
  auto candidates = umr::non_adjacent_source_pairs(parts, selected);
  umr::SourceContactOptions options;
  options.threshold = .75;
  options.max_pairs = 31;
  options.topk = {{1, 3}, {7, 0}, {18, 5}};
  auto [threshold, clearance] =
      umr::source_self_contacts(points, parts, candidates, options);
  auto merged = umr::merge_source_contacts({threshold, clearance});
  auto ground = umr::source_ground_contacts(points, points.size());
  umr::Cache result;
  auto add = [&](const char *key, const auto &v, const char *dtype,
                 std::vector<size_t> shape) {
    std::vector<std::byte> b(v.size() * sizeof(v[0]));
    std::memcpy(b.data(), v.data(), b.size());
    result.emplace_back(key,
                        umr::make_array(dtype, shape, false, std::move(b)));
  };
  add("candidates", candidates, "<i4", {candidates.size(), 2});
  auto contact = [&](std::string prefix, const umr::SourceContact &c) {
    add((prefix + "_pairs").c_str(), c.pairs, "<i4", {c.pairs.size(), 2});
    add((prefix + "_distances").c_str(), c.distances, "<f4",
        {c.distances.size()});
    if (!c.weights.empty())
      add((prefix + "_weights").c_str(), c.weights, "<f4", {c.weights.size()});
  };
  contact("threshold", threshold);
  contact("clearance", clearance);
  contact("merged", merged);
  add("ground", ground.ground, "<f4", {points.size()});
  add("raw_ground", ground.raw, "<f4", {points.size()});
  add("ground_weights", ground.weights, "<f4", {points.size()});
  umr::save_cache(argv[2], result);
}
