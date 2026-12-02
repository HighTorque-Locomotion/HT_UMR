#pragma once
#include "umr/array.hpp"
#include "umr/frame.hpp"
#include "umr/value.hpp"
namespace umr {
struct ObjectSource {
  Value metadata;
  Cache arrays;
  ObjectContact frame(size_t frame) const;
};
ObjectSource
object_source_from_template(const Value &args,
                            const ObjectSource &source_template,
                            const std::vector<int32_t> &frames,
                            const std::vector<std::array<float, 3>> &source,
                            size_t slots, double scale);
std::optional<ObjectSource>
load_object_source(Value &args, const std::filesystem::path &root,
                   const std::vector<int32_t> &frames,
                   const std::vector<std::array<float, 3>> &source,
                   size_t slots, double scale);
} // namespace umr
