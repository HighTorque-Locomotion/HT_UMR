#pragma once
#include "umr/coacd.hpp"
#include <optional>
namespace umr {
std::optional<std::vector<ConvexMesh>>
exact_convex_components(const ConvexMesh &);
}
