#include "umr/source_contacts.hpp"
#include "umr/sort.hpp"
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
namespace umr {
GroundContact source_ground_contacts(const std::vector<Float3> &points,
                                     size_t slots, double threshold) {
  if (!slots || points.size() % slots)
    throw std::invalid_argument("invalid ground contact shape");
  GroundContact out;
  for (auto *v : {&out.ground, &out.raw, &out.weights})
    v->resize(points.size());
  for (size_t start = 0; start < points.size(); start += slots) {
    float minimum = points[start][2];
    for (size_t j = 0; j < slots; ++j) {
      float z = points[start + j][2];
      if (std::isnan(z) || z <= minimum)
        minimum = z;
    }
    for (size_t j = 0; j < slots; ++j) {
      size_t i = start + j;
      float z = points[i][2], ground = std::isnan(z) ? z : std::max(z, 0.f);
      out.raw[i] = z;
      out.weights[i] = z - minimum;
      if (threshold > 0 && ground < static_cast<float>(threshold))
        ground = 0;
      out.ground[i] = ground;
    }
  }
  return out;
}
std::vector<std::array<int, 2>>
non_adjacent_source_pairs(const std::vector<int> &parts,
                          const std::vector<int> &selected, int maximum_part) {
  static const std::set<std::pair<int, int>> adjacent{
      {10, 12}, {3, 12}, {3, 18},  {16, 18}, {3, 16}, {7, 16}, {1, 13},
      {9, 13},  {9, 19}, {17, 19}, {9, 17},  {7, 17}, {4, 7},  {7, 15},
      {14, 15}, {5, 14}, {5, 6},   {2, 15},  {2, 11}, {8, 11}};
  std::vector<std::array<int, 2>> out;
  for (size_t i = 0; i < selected.size(); ++i)
    for (size_t j = i + 1; j < selected.size(); ++j) {
      int a = parts.at(selected[i]), b = parts.at(selected[j]);
      if (a < 1 || a > maximum_part || b < 1 || b > maximum_part || a == b)
        continue;
      if (a > b)
        std::swap(a, b);
      if (!adjacent.contains({a, b}))
        out.push_back({selected[i], selected[j]});
    }
  return out;
}
namespace {
std::pair<SourceContact, SourceContact> evaluate_contacts(
    const std::vector<float> &distances,
    const std::vector<std::array<int, 2>> &pairs,
    const std::map<std::pair<int, int>, std::vector<size_t>> &groups,
    const SourceContactOptions &options) {
  auto ordered = [&](const std::vector<size_t> &ids) {
    std::vector<double> values;
    for (auto id : ids)
      values.push_back(distances.at(id));
    auto order = argsort(values);
    std::vector<size_t> result;
    for (auto index : order)
      result.push_back(ids[index]);
    return result;
  };
  std::vector<size_t> active;
  for (size_t i = 0; i < distances.size(); ++i)
    if (distances[i] <= static_cast<float>(options.threshold))
      active.push_back(i);
  active = ordered(active);
  if (options.max_pairs > 0 &&
      active.size() > static_cast<size_t>(options.max_pairs))
    active.resize(options.max_pairs);
  SourceContact threshold, clearance;
  for (auto i : active) {
    threshold.pairs.push_back(pairs[i]);
    threshold.distances.push_back(distances[i]);
  }
  for (auto &[pair, group] : groups) {
    auto cap = [&](int id) {
      auto it = options.topk.find(id);
      return it == options.topk.end() ? options.default_topk : it->second;
    };
    int count = std::max(cap(pair.first), cap(pair.second));
    if (count <= 0)
      continue;
    auto ids = ordered(group);
    ids.resize(std::min<size_t>(count, ids.size()));
    for (auto i : ids) {
      clearance.pairs.push_back(pairs[i]);
      clearance.distances.push_back(distances[i]);
    }
  }
  clearance.weights.assign(clearance.distances.size(), 1.f);
  if (clearance.distances.size() > 1) {
    std::vector<double> values(clearance.distances.begin(),
                               clearance.distances.end());
    auto order = argsort(values);
    double step = (.1 - 1.) / double(order.size() - 1);
    for (size_t i = 0; i < order.size(); ++i)
      clearance.weights[order[i]] = static_cast<float>(
          i == order.size() - 1 ? .1 : double(i) * step + 1.);
  }
  return {threshold, clearance};
}
} // namespace
std::pair<SourceContact, SourceContact>
source_self_contacts(const std::vector<Float3> &frame,
                     const std::vector<int> &parts,
                     const std::vector<std::array<int, 2>> &pairs,
                     const SourceContactOptions &options) {
  std::vector<float> distances;
  std::map<std::pair<int, int>, std::vector<size_t>> groups;
  for (size_t i = 0; i < pairs.size(); ++i) {
    auto pair = pairs[i];
    auto &a = frame.at(pair[0]);
    auto &b = frame.at(pair[1]);
    float x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
    distances.push_back(std::sqrt((x * x + y * y) + z * z));
    int pa = parts.at(pair[0]), pb = parts.at(pair[1]);
    if (pa > pb)
      std::swap(pa, pb);
    groups[{pa, pb}].push_back(i);
  }
  return evaluate_contacts(distances, pairs, groups, options);
}
PreparedSourceContacts::PreparedSourceContacts(
    const std::vector<int> &parts,
    const std::vector<std::array<int, 2>> &pairs) : pairs_(pairs) {
  for (size_t i = 0; i < pairs_.size(); ++i) {
    auto pair = pairs_[i];
    int pa = parts.at(pair[0]), pb = parts.at(pair[1]);
    if (pa > pb)
      std::swap(pa, pb);
    groups_[{pa, pb}].push_back(i);
  }
}
std::pair<SourceContact, SourceContact> PreparedSourceContacts::evaluate(
    const std::vector<Float3> &frame,
    const SourceContactOptions &options) const {
  std::vector<float> distances;
  for (size_t i = 0; i < pairs_.size(); ++i) {
    auto pair = pairs_[i];
    auto &a = frame.at(pair[0]);
    auto &b = frame.at(pair[1]);
    float x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
    distances.push_back(std::sqrt((x * x + y * y) + z * z));
  }
  return evaluate_contacts(distances, pairs_, groups_, options);
}

SourceContact merge_source_contacts(const std::vector<SourceContact> &groups) {
  SourceContact out;
  std::map<std::array<int, 2>, size_t> indices;
  for (auto &g : groups) {
    if (g.pairs.size() != g.distances.size() ||
        (!g.weights.empty() && g.weights.size() != g.distances.size()))
      throw std::invalid_argument("Self-contact merge count mismatch");
    for (size_t i = 0; i < g.pairs.size(); ++i) {
      auto pair = g.pairs[i];
      if (pair[0] > pair[1])
        std::swap(pair[0], pair[1]);
      float weight = g.weights.empty() ? 1.f : g.weights[i];
      auto it = indices.find(pair);
      if (it == indices.end()) {
        indices[pair] = out.pairs.size();
        out.pairs.push_back(pair);
        out.distances.push_back(g.distances[i]);
        out.weights.push_back(weight);
      } else if (weight > out.weights[it->second]) {
        out.distances[it->second] = g.distances[i];
        out.weights[it->second] = weight;
      }
    }
  }
  return out;
}
} // namespace umr
