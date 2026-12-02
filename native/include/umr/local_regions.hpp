#pragma once
#include "umr/slots.hpp"
#include "umr/smplx.hpp"
namespace umr {
struct LocalRegions {
  std::vector<int> parts, ordinals;
  std::vector<bool> constrained;
  std::vector<std::string> bodies;
  std::vector<Vec3> points, positions, normals;
};
struct RegionBindingAudit {
  std::vector<Vec3> world;
  std::vector<double> qpos;
  double maximum_error;
};
LocalRegions load_local_regions(const std::filesystem::path &);
Value calibrate_region_labels(std::vector<int> &, const LocalRegions &);
RegionBindingAudit apply_local_regions(const mjModel *, const Value &,
                                       const std::string &, SlotTemplate &,
                                       const LocalRegions &);
} // namespace umr
