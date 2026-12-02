#pragma once
#include <mujoco/mujoco.h>
#include <string>
#include <vector>
namespace umr {
struct CollisionCache {
  std::vector<int> robot_geoms, ground_geoms;
  std::vector<std::string> labels;
};
struct ObjectCollisionCache {
  mjModel *model;
  mjData *data;
  int robot_nq, robot_nv, object_qadr;
  CollisionCache geometry;
};
struct CollisionRows {
  std::vector<std::vector<double>> jacobians;
  std::vector<double> distances;
};
std::vector<double>
collision_relative_jacobian(const mjModel *, const mjData *, int, int,
                            const std::vector<std::string> &, const double *,
                            double);
CollisionRows self_collision_rows(mjModel *, mjData *, const CollisionCache *,
                                  double);
CollisionRows ground_collision_rows(mjModel *, mjData *, const CollisionCache *,
                                    double margin, double threshold,
                                    int maximum);
CollisionRows object_collision_rows(const std::vector<double> &qpos,
                                    const std::vector<double> &pose,
                                    ObjectCollisionCache *, double margin,
                                    double threshold, int maximum);
} // namespace umr
