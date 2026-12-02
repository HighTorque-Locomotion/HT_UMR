#pragma once
#include "umr/mesh_binding.hpp"
#include <map>
namespace umr {
struct SourceContact {
  std::vector<std::array<int, 2>> pairs;
  std::vector<float> distances, weights;
};
struct GroundContact {
  std::vector<float> ground, raw, weights;
};
GroundContact source_ground_contacts(const std::vector<Float3> &, size_t slots,
                                     double threshold = .005);
std::vector<std::array<int, 2>>
non_adjacent_source_pairs(const std::vector<int> &parts,
                          const std::vector<int> &selected,
                          int maximum_part = 19);
struct SourceContactOptions {
  double threshold = .10;
  int max_pairs = 256, default_topk = 1;
  std::map<int, int> topk;
};
// Owns immutable candidate order and lexicographically ordered body groups.
// Construct once per feature batch; evaluate keeps all frame scratch local.
class PreparedSourceContacts {
  std::vector<std::array<int, 2>> pairs_;
  std::map<std::pair<int, int>, std::vector<size_t>> groups_;
public:
  PreparedSourceContacts(const std::vector<int> &parts,
                         const std::vector<std::array<int, 2>> &pairs);
  std::pair<SourceContact, SourceContact>
  evaluate(const std::vector<Float3> &frame,
           const SourceContactOptions &options) const;
};
std::pair<SourceContact, SourceContact> source_self_contacts(
    const std::vector<Float3> &frame, const std::vector<int> &parts,
    const std::vector<std::array<int, 2>> &pairs, const SourceContactOptions &);
SourceContact merge_source_contacts(const std::vector<SourceContact> &);
} // namespace umr
