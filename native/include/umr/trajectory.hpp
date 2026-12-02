#pragma once
#include "umr/frame.hpp"
#include <functional>
namespace umr {
struct DirectionResult {
  size_t frames = 0, nq = 0;
  std::vector<float> qpos, costs;
  std::vector<double> raw_qpos, raw_costs;
  size_t qp_calls = 0;
};
struct BidirectionalSelection {
  std::vector<bool> backward;
  std::vector<double> scores;
};
struct TrajectoryOptions {
  std::function<void(size_t, bool, const FrameResult *)> observer;
  size_t frames = 0;
  int initial_iterations = 0;
  bool bidirectional = false;
  double continuity_cost = 0, switch_cost = 0;
};
struct TrajectoryResult {
  DirectionResult forward, backward, selected;
  BidirectionalSelection selection;
};
// Native source reader supplies a frame and its initial pose; the trajectory
// owns all warm-start/anchor state and never delegates this state to a caller.
using FrameReader = std::function<FrameInput(size_t)>;
BidirectionalSelection select_bidirectional(const DirectionResult &,
                                            const DirectionResult &,
                                            const std::vector<int> &joint_qpos,
                                            double continuity_cost,
                                            double switch_cost);
TrajectoryResult solve_trajectory(mjModel *, mjData *, const SlotTemplate &,
                                  const FrameReader &, const FrameOptions &,
                                  const TrajectoryOptions &,
                                  const CollisionCache *self_cache = nullptr,
                                  const CollisionCache *ground_cache = nullptr,
                                  ObjectCollisionCache *object_cache = nullptr);
} // namespace umr
