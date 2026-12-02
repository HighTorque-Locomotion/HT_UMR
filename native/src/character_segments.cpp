#include "umr/character_segments.hpp"
#include "umr/config.hpp"
#include "umr/random.hpp"
#include "umr/sort.hpp"
#include <algorithm>
#include <cmath>
#include <set>
namespace umr {
namespace {
double number(const Value &v) {
  if (v.kind == Value::Kind::Float)
    return v.real;
  if (v.kind == Value::Kind::Bool)
    return v.boolean;
  return std::stod(v.text);
}
} // namespace
std::vector<Segment> character_segments(const Value &config) {
  std::vector<Segment> out;
  std::vector<std::string> names = {
      "pelvis",          "torso",           "head",
      "left_upper_arm",  "left_lower_arm",  "left_hand",
      "right_upper_arm", "right_lower_arm", "right_hand",
      "left_thigh",      "left_shin",       "left_foot",
      "right_thigh",     "right_shin",      "right_foot"};
  int samples[] = {24, 42, 16, 12, 12, 8, 12, 12, 8, 20, 15, 20, 20, 15, 20};
  for (size_t i = 0; i < names.size(); ++i)
    out.push_back({names[i], int(i + 1), samples[i], 10, 0});
  auto cfg = config_section(config_section(config, "solver"),
                            "character_body_segment");
  if (auto *schema = cfg.find("schema"))
    if (schema->kind != Value::Kind::String ||
        schema->text != "mimickit_humanoid_body_v1")
      throw Error("ValueError", "Unknown character body segment schema");
  if (auto *cost = cfg.find("cost_config");
      cost && cost->kind != Value::Kind::Null) {
    if (cost->kind != Value::Kind::Object)
      throw Error("AttributeError", "cost_config has no items");
    for (auto &[name, value] : cost->entries) {
      auto found = std::find(names.begin(), names.end(), name);
      if (found == names.end())
        throw Error("KeyError",
                    "Unknown character segment names in cost_config: " + name);
      if (value.kind != Value::Kind::Object)
        throw Error("AttributeError", "segment cost has no get");
      auto &s = out[found - names.begin()];
      auto get = [&](const char *key) {
        auto *v = value.find(key);
        return v ? number(*v) : 0.;
      };
      s.samples = get("sample_slots");
      s.point_cost = get("point_cost");
      s.normal_cost = get("normal_cost");
    }
  }
  return out;
}
std::vector<int> sample_character_slots(const std::vector<int> &parts,
                                        const std::vector<Segment> &segments,
                                        uint64_t seed) {
  Pcg64 rng(seed);
  std::vector<int> out;
  for (auto &s : segments) {
    std::vector<int> candidates;
    for (size_t i = 0; i < parts.size(); ++i)
      if (parts[i] == s.id)
        candidates.push_back(i);
    if (s.samples <= 0)
      continue;
    if (size_t(s.samples) >= candidates.size())
      out.insert(out.end(), candidates.begin(), candidates.end());
    else
      for (auto i : rng.choice(candidates.size(), s.samples))
        out.push_back(candidates[i]);
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}
SourceContact character_self_contacts(const std::vector<Float3> &points,
                                      const std::vector<int> &parts,
                                      const std::vector<int> &selected,
                                      double threshold, int maximum) {
  std::set<std::pair<int, int>> adjacent = {
      {1, 2}, {2, 3},  {2, 4},   {2, 7},   {4, 5},  {5, 6},   {7, 8},
      {8, 9}, {1, 10}, {10, 11}, {11, 12}, {1, 13}, {13, 14}, {14, 15}};
  std::vector<std::array<int, 2>> pairs;
  std::vector<double> distances;
  for (size_t a = 0; a < selected.size(); ++a)
    for (size_t b = a + 1; b < selected.size(); ++b) {
      int i = selected[a], j = selected[b], pi = parts.at(i), pj = parts.at(j);
      if (pi < 1 || pi > 15 || pj < 1 || pj > 15 || pi == pj ||
          adjacent.contains(std::minmax(pi, pj)))
        continue;
      auto x = points.at(i), y = points.at(j);
      float dx = x[0] - y[0], dy = x[1] - y[1], dz = x[2] - y[2];
      float d = std::sqrt((dx * dx + dy * dy) + dz * dz);
      if (d <= float(threshold)) {
        pairs.push_back({i, j});
        distances.push_back(d);
      }
    }
  auto order = argsort(distances);
  if (maximum > 0 && order.size() > size_t(maximum))
    order.resize(maximum);
  SourceContact out;
  for (auto i : order) {
    out.pairs.push_back(pairs[i]);
    out.distances.push_back(distances[i]);
  }
  return out;
}
} // namespace umr
