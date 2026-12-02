#pragma once
#include "umr/object_source.hpp"
#include <memory>
namespace umr {
struct OwnedObjectCollision {
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model{nullptr,
                                                            mj_deleteModel};
  std::unique_ptr<mjData, decltype(&mj_deleteData)> data{nullptr,
                                                         mj_deleteData};
  ObjectCollisionCache cache{};
};
std::unique_ptr<OwnedObjectCollision>
build_object_collision(const std::filesystem::path &, const ObjectSource *,
                       const mjModel *, Value &args);
} // namespace umr
