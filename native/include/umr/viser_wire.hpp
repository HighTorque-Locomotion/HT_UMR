#pragma once
#include "umr/value.hpp"
#include <cstddef>
#include <span>
#include <vector>
namespace umr {
using WireBytes = std::vector<std::byte>;
// Binary messagepack values decode to {__binary_index, dtype:"|u1"}; the
// caller owns raw buffers separately, as in Viser's ndarray wire placeholders.
Value decode_viser_message(std::span<const std::byte>,
                           std::vector<WireBytes> &);
WireBytes encode_viser_metadata(const Value &);
WireBytes encode_viser_window(const Value &messages, double timestamp,
                              const std::vector<WireBytes> &buffers);
} // namespace umr
