#pragma once
#include "umr/segments.hpp"
#include "umr/source_contacts.hpp"
namespace umr {
std::vector<Segment> character_segments(const Value &);
std::vector<int> sample_character_slots(const std::vector<int> &,
                                        const std::vector<Segment> &, uint64_t);
SourceContact character_self_contacts(const std::vector<Float3> &,
                                      const std::vector<int> &,
                                      const std::vector<int> &, double, int);
} // namespace umr
